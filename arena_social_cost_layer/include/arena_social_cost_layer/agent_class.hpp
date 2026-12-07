#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace arena_social_cost_layer
{

/// What a pedestrian can do about a robot, from their humansim agent type (`perception`,
/// `local_planner_params`, top-level motion limits).
struct Abilities
{
  double sense_range = 5.0;  // m at which they notice a robot: sight (shifted by robot_awareness
                             // detection), proximity sense or cane reach, whichever is farthest
  bool notices = true;  // false with robot_awareness blind
  bool yields = true;  // false with robot_awareness yields: false (not_yielding)
  bool steps_aside = true;  // false when they do not yield (robot_awareness yields: false) or
                            // stop for robots instead (robot_response: halt)
  double reaction_time = 0.5;  // s, the local planner's relaxation_time
  double accel = 1.5;  // m/s^2, max_acceleration
  double cane_reach = 0.0;  // m ahead, the cane rectangle they sense with
  double cane_width = 0.0;  // m across
  double footprint_length = 0.0;  // m, locomotion.footprint_length; 0 = a disk
  std::string aid;  // the type's `device: {kind}`, "" = none
  double max_speed = 1.5;  // m/s, max_velocity
  double turn_rate = 2.0;  // rad/s, pivot_angular_velocity
  bool turns_to_move_sideways = false;  // locomotion.kinematics along_heading: cannot sidestep
  bool resolved = true;  // false when the type or a type it extends could not be read
};

/// Ground-truth class of a pedestrian from its humansim agent type (`Pedestrian.agent_type`): the
/// type's `interaction_class`, following `extends` the way humansim does. A type is a builtin name,
/// read from `<builtin_dir>/<name>.yaml`, or a yaml path whose `extends` names a builtin; empty is
/// `adult`.
class AgentClassResolver
{
public:
  explicit AgentClassResolver(std::string builtin_dir = "");

  /// The type's interaction_class, "" when it has none or its chain cannot be read. Each type is
  /// read once.
  const std::string & interactionClass(const std::string & agent_type);

  /// Whether interactionClass(agent_type) could not read the type or a type it extends, for
  /// logging.
  bool unresolved(const std::string & agent_type) const;

  /// What a person of this type can do about a robot, read from the type and the types it extends
  /// the way humansim merges them, as distribution means. Each type is read once.
  const Abilities & abilities(const std::string & agent_type);

private:
  bool resolve(const std::string & agent_type, int depth, std::string & cls) const;

  std::string builtin_dir_;
  std::unordered_map<std::string, std::string> cache_;
  std::unordered_map<std::string, bool> failed_;
  std::unordered_map<std::string, Abilities> abilities_;
};

/// Share directory of humansim's builtin agent types, "" when arena_humansim is not installed.
std::string defaultAgentTypesDir();

}  // namespace arena_social_cost_layer
