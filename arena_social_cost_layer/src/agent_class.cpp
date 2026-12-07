#include "arena_social_cost_layer/agent_class.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "yaml-cpp/yaml.h"

namespace arena_social_cost_layer
{

namespace
{

constexpr int kMaxExtends = 16;

bool isPath(const std::string & agent_type)
{
  const std::string ext = ".yaml";
  return agent_type.find('/') != std::string::npos ||
         (agent_type.size() >= ext.size() &&
         agent_type.compare(agent_type.size() - ext.size(), ext.size(), ext) == 0);
}

}  // namespace

AgentClassResolver::AgentClassResolver(std::string builtin_dir)
: builtin_dir_(std::move(builtin_dir)) {}

const std::string & AgentClassResolver::interactionClass(const std::string & agent_type)
{
  const auto it = cache_.find(agent_type);
  if (it != cache_.end()) {
    return it->second;
  }
  std::string cls;
  failed_[agent_type] = !resolve(agent_type.empty() ? "adult" : agent_type, 0, cls);
  return cache_.emplace(agent_type, std::move(cls)).first->second;
}

bool AgentClassResolver::unresolved(const std::string & agent_type) const
{
  const auto it = failed_.find(agent_type);
  return it != failed_.end() && it->second;
}

namespace
{

/// Mean of a humansim ParamDist (a number or a {mean, std, ...} map), `fallback` when absent.
double mean(const YAML::Node & node, double fallback)
{
  if (!node) {
    return fallback;
  }
  if (node.IsMap()) {
    return node["mean"] ? node["mean"].as<double>() : fallback;
  }
  return node.as<double>();
}

/// Spread of a ParamDist: its std, 0 for a bare number, `fallback` (the default's) when absent.
double stdev(const YAML::Node & node, double fallback)
{
  if (!node) {
    return fallback;
  }
  return node.IsMap() && node["std"] ? node["std"].as<double>() : 0.0;
}

/// The robot_awareness shift: `detection` in sigmas of vision_range, `blind`, `yields`. Presets as
/// humansim's AWARENESS_PRESETS; a mixture list counts as normal.
void readAwareness(const YAML::Node & node, double & detection, bool & blind, bool & yields)
{
  detection = 0.0;
  blind = false;
  yields = true;
  if (!node || node.IsNull() || node.IsSequence()) {
    return;
  }
  if (node.IsScalar()) {
    const auto text = node.as<std::string>();
    if (text == "blind" || text == "false") {
      blind = true;
    } else if (text == "not_yielding") {
      yields = false;
    } else if (text == "distracted") {
      detection = -5.0;
    }
    return;
  }
  if (node.IsMap()) {
    detection = mean(node["detection"], 0.0);
    blind = node["blind"] && node["blind"].as<bool>();
    yields = !node["yields"] || node["yields"].as<bool>();
  }
}

}  // namespace

const Abilities & AgentClassResolver::abilities(const std::string & agent_type)
{
  const auto it = abilities_.find(agent_type);
  if (it != abilities_.end()) {
    return it->second;
  }
  // the chain from the type up to its root, then merged root first: perception and
  // local_planner_params key by key, everything else replaced, as humansim's loader does
  std::vector<YAML::Node> chain;
  bool resolved = true;
  std::string type = agent_type.empty() ? "adult" : agent_type;
  for (int depth = 0; depth <= kMaxExtends; ++depth) {
    std::string path = type;
    if (!isPath(type)) {
      if (builtin_dir_.empty()) {
        resolved = false;
        break;
      }
      path = builtin_dir_ + "/" + type + ".yaml";
    }
    try {
      chain.push_back(YAML::LoadFile(path));
    } catch (const YAML::Exception &) {
      resolved = false;
      break;
    }
    const YAML::Node & node = chain.back();
    if (!node["extends"] || !node["extends"].IsScalar()) {
      break;
    }
    type = node["extends"].as<std::string>();
  }
  YAML::Node top(YAML::NodeType::Map);
  YAML::Node perception(YAML::NodeType::Map);
  YAML::Node planner(YAML::NodeType::Map);
  YAML::Node locomotion(YAML::NodeType::Map);
  for (auto node = chain.rbegin(); node != chain.rend(); ++node) {
    for (const auto & kv : *node) {
      const auto key = kv.first.as<std::string>();
      if (key == "perception" && kv.second.IsMap()) {
        for (const auto & p : kv.second) {
          perception[p.first.as<std::string>()] = p.second;
        }
      } else if (key == "locomotion" && kv.second.IsMap()) {
        for (const auto & p : kv.second) {
          locomotion[p.first.as<std::string>()] = p.second;
        }
      } else if (key == "local_planner_params" && kv.second.IsMap()) {
        for (const auto & p : kv.second) {
          planner[p.first.as<std::string>()] = p.second;
        }
      } else {
        top[key] = kv.second;
      }
    }
  }

  Abilities a;
  a.resolved = resolved;
  double detection = 0.0;
  bool blind = false;
  bool yields = true;
  try {
    readAwareness(perception["robot_awareness"], detection, blind, yields);
    // humansim defaults (types.py PerceptionDist): vision_range 5.0 +- 0.5, proximity_sense 1.0
    const double vision = mean(perception["vision_range"], 5.0);
    const double sight = std::clamp(vision + detection * stdev(perception["vision_range"], 0.5),
        0.0, vision);
    a.cane_reach = mean(perception["cane_reach"], 0.0);
    a.cane_width = mean(perception["cane_width"], 0.0);
    a.sense_range = std::max({sight, mean(perception["proximity_sense"], 1.0), a.cane_reach});
    a.notices = !blind;
    const bool halts = perception["robot_response"] &&
      perception["robot_response"].as<std::string>() == "halt";
    a.yields = yields;
    a.steps_aside = yields && !halts;
    a.reaction_time = mean(planner["relaxation_time"], 0.5);  // SFM and HSFM default 0.5 s
    a.accel = mean(top["max_acceleration"], 1.5);
    a.footprint_length = mean(locomotion["footprint_length"], 0.0);  // under locomotion
    a.max_speed = mean(top["max_velocity"], 1.5);  // humansim defaults (types.py AgentType)
    a.turn_rate = mean(top["pivot_angular_velocity"], 2.0);
    a.turns_to_move_sideways = locomotion["kinematics"] &&
      locomotion["kinematics"].as<std::string>() == "along_heading";
    if (top["device"] && top["device"].IsMap() && top["device"]["kind"]) {
      a.aid = top["device"]["kind"].as<std::string>();
    }
  } catch (const YAML::Exception &) {
    a = Abilities{};
    a.resolved = false;
  }
  return abilities_.emplace(agent_type, a).first->second;
}

bool AgentClassResolver::resolve(const std::string & agent_type, int depth, std::string & cls) const
{
  if (depth > kMaxExtends) {
    return false;
  }
  std::string path = agent_type;
  if (!isPath(agent_type)) {
    if (builtin_dir_.empty()) {
      return false;
    }
    path = builtin_dir_ + "/" + agent_type + ".yaml";
  }
  try {
    const YAML::Node node = YAML::LoadFile(path);
    if (node["interaction_class"] && node["interaction_class"].IsScalar()) {
      cls = node["interaction_class"].as<std::string>();
      return true;
    }
    if (node["extends"] && node["extends"].IsScalar()) {
      return resolve(node["extends"].as<std::string>(), depth + 1, cls);
    }
  } catch (const YAML::Exception &) {
    return false;
  }
  cls.clear();  // the end of the chain without one: humansim's default, no class
  return true;
}

std::string defaultAgentTypesDir()
{
  try {
    return ament_index_cpp::get_package_share_directory("arena_humansim") + "/config/agent_types";
  } catch (const std::exception &) {
    return "";
  }
}

}  // namespace arena_social_cost_layer
