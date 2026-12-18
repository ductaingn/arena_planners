#include "arena_social_cost_layer/social_cost_layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "arena_social_cost_layer/cost_math.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace arena_social_cost_layer
{

namespace
{

struct InteractionGroup
{
  int32_t interaction_id;
  uint8_t interaction_type;
  std::vector<size_t> members;
};

double yawOf(const arena_people_msgs::msg::PedestrianFrame & peds, size_t idx)
{
  const double x = peds.orientation[4 * idx];
  const double y = peds.orientation[4 * idx + 1];
  const double z = peds.orientation[4 * idx + 2];
  const double w = peds.orientation[4 * idx + 3];
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

double speedOf(const arena_people_msgs::msg::PedestrianFrame & peds, size_t idx)
{
  return std::hypot(peds.linear[3 * idx], peds.linear[3 * idx + 1]);
}

double yawOf(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

double speedOf(const arena_people_msgs::msg::Pedestrian & ped)
{
  return std::hypot(ped.twist.linear.x, ped.twist.linear.y);
}

/// Row `idx` of a frame as a Pedestrian, with the fields the capability zones read (pose, twist,
/// radius, agent type, interaction and the posed aid).
arena_people_msgs::msg::Pedestrian rowOf(
  const arena_people_msgs::msg::PedestrianFrame & peds, size_t idx)
{
  arena_people_msgs::msg::Pedestrian ped;
  ped.id = peds.id[idx];
  ped.name = idx < peds.name.size() ? peds.name[idx] : std::string{};
  ped.agent_type = peds.agent_type[idx];
  ped.pose.position.x = peds.position[3 * idx];
  ped.pose.position.y = peds.position[3 * idx + 1];
  ped.pose.position.z = peds.position[3 * idx + 2];
  ped.pose.orientation.x = peds.orientation[4 * idx];
  ped.pose.orientation.y = peds.orientation[4 * idx + 1];
  ped.pose.orientation.z = peds.orientation[4 * idx + 2];
  ped.pose.orientation.w = peds.orientation[4 * idx + 3];
  ped.twist.linear.x = peds.linear[3 * idx];
  ped.twist.linear.y = peds.linear[3 * idx + 1];
  ped.twist.linear.z = peds.linear[3 * idx + 2];
  ped.twist.angular.z = idx * 3 + 2 < peds.angular.size() ? peds.angular[3 * idx + 2] : 0.0;
  ped.animation_state = peds.animation_state[idx];
  ped.radius = idx < peds.radius.size() ? peds.radius[idx] : 0.0f;
  ped.interaction_id = peds.interaction_id[idx];
  ped.interaction_type = peds.interaction_type[idx];
  if (idx < peds.device_kind.size()) {
    ped.device.kind = peds.device_kind[idx];
  }
  if (idx + 1 < peds.device_offset.size()) {
    for (uint32_t k = peds.device_offset[idx]; k < peds.device_offset[idx + 1]; ++k) {
      geometry_msgs::msg::Point32 q;
      q.x = peds.device_footprint[3 * k];
      q.y = peds.device_footprint[3 * k + 1];
      q.z = peds.device_footprint[3 * k + 2];
      ped.device.footprint.push_back(q);
    }
  }
  return ped;
}

/// Box around a body's span grown by reach.
Box bodyBox(const AnisotropicBody & body, double reach)
{
  const double bx = body.fx - body.length * std::cos(body.yaw);
  const double by = body.fy - body.length * std::sin(body.yaw);
  return segmentBox(body.fx, body.fy, bx, by, reach);
}

std::vector<InteractionGroup> interactionGroups(
  const arena_people_msgs::msg::PedestrianFrame & peds)
{
  std::vector<int32_t> ids;
  std::vector<InteractionGroup> groups;
  for (size_t idx = 0; idx < peds.id.size(); ++idx) {
    const int32_t interaction_id = peds.interaction_id[idx];
    if (interaction_id < 0) {
      continue;
    }
    const auto it = std::find(ids.begin(), ids.end(), interaction_id);
    if (it == ids.end()) {
      ids.push_back(interaction_id);
      groups.push_back({interaction_id, peds.interaction_type[idx], {idx}});
    } else {
      groups[std::distance(ids.begin(), it)].members.push_back(idx);
    }
  }
  return groups;
}

struct CellWindow
{
  int i0;
  int j0;
  int i1;
  int j1;
};

/// Cells of a world box inside the grid and [min_i,max_i) x [min_j,max_j), half-open.
CellWindow cellWindow(
  const nav2_costmap_2d::Costmap2D & grid, const Box & box,
  int min_i, int min_j, int max_i, int max_j)
{
  CellWindow w{};
  grid.worldToMapEnforceBounds(box.min_x, box.min_y, w.i0, w.j0);
  grid.worldToMapEnforceBounds(box.max_x, box.max_y, w.i1, w.j1);
  w.i0 = std::max(min_i, w.i0);
  w.j0 = std::max(min_j, w.j0);
  w.i1 = std::min(max_i, w.i1 + 1);
  w.j1 = std::min(max_j, w.j1 + 1);
  return w;
}

}  // namespace

void SocialCostLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error{"Failed to lock node in SocialCostLayer::onInitialize"};
  }

  declareParameter("enabled", rclcpp::ParameterValue(true));
  declareParameter("peds_topic", rclcpp::ParameterValue(peds_topic_));
  declareParameter("personal_space_radius", rclcpp::ParameterValue(personal_space_radius_));
  declareParameter("personal_space_sigma", rclcpp::ParameterValue(personal_space_sigma_));
  declareParameter("group_extra_radius", rclcpp::ParameterValue(group_extra_radius_));
  declareParameter("group_sigma", rclcpp::ParameterValue(group_sigma_));
  declareParameter("falloff_shape", rclcpp::ParameterValue(falloff_shape_));
  declareParameter("max_cost_value", rclcpp::ParameterValue(static_cast<int>(max_cost_value_)));
  declareParameter("stale_timeout", rclcpp::ParameterValue(stale_timeout_s_));
  declareParameter("cost_scale", rclcpp::ParameterValue(cost_scale_));
  declareParameter("cost_bias", rclcpp::ParameterValue(cost_bias_));
  declareParameter("interaction_weights", rclcpp::ParameterValue(interaction_weights_));
  declareParameter("anisotropic_classes", rclcpp::ParameterValue(anisotropic_classes_));
  declareParameter("agent_types_dir", rclcpp::ParameterValue(std::string{}));
  declareParameter("push_interaction_type", rclcpp::ParameterValue(push_interaction_type_));
  declareParameter("wheelchair_sigma_front",
      rclcpp::ParameterValue(anisotropic_params_.sigma_front));
  declareParameter("wheelchair_sigma_back", rclcpp::ParameterValue(anisotropic_params_.sigma_back));
  declareParameter("wheelchair_sigma_side", rclcpp::ParameterValue(anisotropic_params_.sigma_side));
  declareParameter(
    "wheelchair_front_speed_gain", rclcpp::ParameterValue(anisotropic_params_.front_speed_gain));
  declareParameter("wheelchair_amplitude", rclcpp::ParameterValue(anisotropic_params_.amplitude));
  declareParameter("wheelchair_cutoff", rclcpp::ParameterValue(anisotropic_params_.cutoff));
  declareParameter("capability_zones", rclcpp::ParameterValue(capability_zones_));
  declareParameter("front_margin", rclcpp::ParameterValue(front_margin_));
  declareParameter("back_margin", rclcpp::ParameterValue(back_margin_));
  declareParameter("side_margin", rclcpp::ParameterValue(side_margin_));
  declareParameter("path_ahead", rclcpp::ParameterValue(path_ahead_));
  declareParameter("min_peak", rclcpp::ParameterValue(min_peak_));
  declareParameter("zone_shape", rclcpp::ParameterValue(zone_shape_));
  declareParameter("zone_cutoff", rclcpp::ParameterValue(zone_cutoff_));
  declareParameter("chair_turn_sweep", rclcpp::ParameterValue(chair_turn_sweep_));
  declareParameter("chair_turn_lead", rclcpp::ParameterValue(chair_turn_lead_));
  declareParameter("robot_half_width", rclcpp::ParameterValue(robot_half_width_));
  declareParameter("robot_speed", rclcpp::ParameterValue(robot_speed_));
  declareParameter("aid_cost", rclcpp::ParameterValue(aid_cost_));

  node->get_parameter(name_ + ".enabled", enabled_);
  node->get_parameter(name_ + ".peds_topic", peds_topic_);
  node->get_parameter(name_ + ".personal_space_radius", personal_space_radius_);
  node->get_parameter(name_ + ".personal_space_sigma", personal_space_sigma_);
  node->get_parameter(name_ + ".group_extra_radius", group_extra_radius_);
  node->get_parameter(name_ + ".group_sigma", group_sigma_);
  node->get_parameter(name_ + ".falloff_shape", falloff_shape_);
  int max_cost_param = max_cost_value_;
  node->get_parameter(name_ + ".max_cost_value", max_cost_param);
  constexpr int kMaxCost = static_cast<int>(nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE) - 1;
  max_cost_value_ = static_cast<unsigned char>(std::clamp(max_cost_param, 0, kMaxCost));
  node->get_parameter(name_ + ".stale_timeout", stale_timeout_s_);
  node->get_parameter(name_ + ".cost_scale", cost_scale_);
  node->get_parameter(name_ + ".cost_bias", cost_bias_);
  node->get_parameter(name_ + ".interaction_weights", interaction_weights_);
  node->get_parameter(name_ + ".anisotropic_classes", anisotropic_classes_);
  std::string agent_types_dir;
  node->get_parameter(name_ + ".agent_types_dir", agent_types_dir);
  if (agent_types_dir.empty()) {
    agent_types_dir = defaultAgentTypesDir();
  }
  classes_ = AgentClassResolver{agent_types_dir};
  node->get_parameter(name_ + ".push_interaction_type", push_interaction_type_);
  node->get_parameter(name_ + ".wheelchair_sigma_front", anisotropic_params_.sigma_front);
  node->get_parameter(name_ + ".wheelchair_sigma_back", anisotropic_params_.sigma_back);
  node->get_parameter(name_ + ".wheelchair_sigma_side", anisotropic_params_.sigma_side);
  node->get_parameter(
    name_ + ".wheelchair_front_speed_gain", anisotropic_params_.front_speed_gain);
  node->get_parameter(name_ + ".wheelchair_amplitude", anisotropic_params_.amplitude);
  node->get_parameter(name_ + ".wheelchair_cutoff", anisotropic_params_.cutoff);
  anisotropic_params_.shape = falloff_shape_;
  node->get_parameter(name_ + ".capability_zones", capability_zones_);
  node->get_parameter(name_ + ".front_margin", front_margin_);
  node->get_parameter(name_ + ".back_margin", back_margin_);
  node->get_parameter(name_ + ".side_margin", side_margin_);
  node->get_parameter(name_ + ".path_ahead", path_ahead_);
  node->get_parameter(name_ + ".min_peak", min_peak_);
  node->get_parameter(name_ + ".zone_shape", zone_shape_);
  node->get_parameter(name_ + ".zone_cutoff", zone_cutoff_);
  node->get_parameter(name_ + ".chair_turn_sweep", chair_turn_sweep_);
  node->get_parameter(name_ + ".chair_turn_lead", chair_turn_lead_);
  node->get_parameter(name_ + ".robot_half_width", robot_half_width_);
  node->get_parameter(name_ + ".robot_speed", robot_speed_);
  node->get_parameter(name_ + ".aid_cost", aid_cost_);
  zones_pub_ = node->create_publisher<nav_msgs::msg::OccupancyGrid>(
    name_ + "/zones", rclcpp::QoS(1).transient_local());

  const PersonalSpaceParams defaults{};
  const double sigma_scale = personal_space_sigma_ / defaults.base_sigma;
  personal_space_params_.base_sigma = personal_space_sigma_;
  personal_space_params_.alert_sigma = defaults.alert_sigma * sigma_scale;
  personal_space_params_.danger_sigma = defaults.danger_sigma * sigma_scale;
  personal_space_params_.shape = falloff_shape_;

  reach_ = std::max(personal_space_radius_, group_extra_radius_);

  auto sub_opt = rclcpp::SubscriptionOptions();
  sub_opt.callback_group = callback_group_;
  peds_sub_ = node->create_subscription<arena_people_msgs::msg::PedestrianFrame>(
    peds_topic_, rclcpp::SensorDataQoS(),
    std::bind(&SocialCostLayer::pedestriansCallback, this, std::placeholders::_1), sub_opt);

  RCLCPP_INFO(
    node->get_logger(), "SocialCostLayer '%s' initialized: enabled=%s, subscribing to '%s' "
    "(resolved: '%s'), agent types from '%s'", name_.c_str(), enabled_ ? "true" : "false",
    peds_topic_.c_str(), peds_sub_->get_topic_name(), agent_types_dir.c_str());

  current_ = true;
}

void SocialCostLayer::activate()
{
  if (zones_pub_) {
    zones_pub_->on_activate();
  }
}

void SocialCostLayer::deactivate()
{
  if (zones_pub_) {
    zones_pub_->on_deactivate();
  }
}

double SocialCostLayer::interactionWeight(uint8_t interaction_type) const
{
  if (interaction_type >= interaction_weights_.size()) {
    return 0.0;
  }
  return interaction_weights_[interaction_type];
}

double SocialCostLayer::personalSpaceSigma(uint8_t animation_state) const
{
  using Pedestrian = arena_people_msgs::msg::Pedestrian;
  switch (animation_state) {
    case Pedestrian::PANIC:
    case Pedestrian::THREATENING:
      return personal_space_params_.danger_sigma;
    case Pedestrian::SURPRISED:
    case Pedestrian::CURIOUS:
      return personal_space_params_.alert_sigma;
    default:
      return personal_space_params_.base_sigma;
  }
}

double SocialCostLayer::personalSpaceAmplitude(uint8_t animation_state) const
{
  using Pedestrian = arena_people_msgs::msg::Pedestrian;
  switch (animation_state) {
    case Pedestrian::PANIC:
    case Pedestrian::THREATENING:
      return personal_space_params_.danger_amplitude;
    case Pedestrian::SURPRISED:
    case Pedestrian::CURIOUS:
      return personal_space_params_.alert_amplitude;
    default:
      return personal_space_params_.base_amplitude;
  }
}

bool SocialCostLayer::isAnisotropic(const std::string & agent_type)
{
  const std::string & cls = classes_.interactionClass(agent_type);
  if (classes_.unresolved(agent_type) && warned_types_.insert(agent_type).second) {
    if (auto node = node_.lock()) {
      RCLCPP_WARN(
        node->get_logger(),
          "SocialCostLayer '%s': cannot read agent type '%s' (or a type it extends), "
        "treating it as a plain pedestrian", name_.c_str(), agent_type.c_str());
    }
  }
  return !cls.empty() &&
         std::find(anisotropic_classes_.begin(), anisotropic_classes_.end(), cls) !=
         anisotropic_classes_.end();
}

std::vector<AnisotropicBody> SocialCostLayer::anisotropicBodies(
  const arena_people_msgs::msg::PedestrianFrame & peds, std::vector<bool> & covered,
  std::vector<int32_t> & pushes)
{
  const size_t count = peds.id.size();
  std::vector<bool> chair(count, false);
  for (size_t idx = 0; idx < count; ++idx) {
    chair[idx] = isAnisotropic(peds.agent_type[idx]);
  }
  covered.assign(count, false);
  pushes.clear();
  std::vector<AnisotropicBody> bodies;

  // a pushed pair: one body from the pusher's back to the chair's front, along the chair's heading
  for (const auto & group : interactionGroups(peds)) {
    if (static_cast<int>(group.interaction_type) != push_interaction_type_ ||
      group.members.size() != 2 || chair[group.members[0]] == chair[group.members[1]])
    {
      continue;
    }
    const size_t rider = chair[group.members[0]] ? group.members[0] : group.members[1];
    const size_t pusher = rider == group.members[0] ? group.members[1] : group.members[0];
    const double rx = peds.position[3 * rider];
    const double ry = peds.position[3 * rider + 1];
    const double px = peds.position[3 * pusher];
    const double py = peds.position[3 * pusher + 1];
    const double yaw = yawOf(peds, rider);
    const double behind = -((px - rx) * std::cos(yaw) + (py - ry) * std::sin(yaw));
    bodies.push_back({rx, ry, yaw, std::max(behind, 0.0), speedOf(peds, rider),
        anisotropic_params_});
    covered[rider] = true;
    covered[pusher] = true;
    pushes.push_back(group.interaction_id);
  }
  for (size_t idx = 0; idx < count; ++idx) {
    if (chair[idx] && !covered[idx]) {
      bodies.push_back({peds.position[3 * idx], peds.position[3 * idx + 1], yawOf(peds, idx), 0.0,
          speedOf(peds, idx), anisotropic_params_});
      covered[idx] = true;
    }
  }
  return bodies;
}

Extent SocialCostLayer::extentOf(
  const arena_people_msgs::msg::Pedestrian & ped, const Abilities & abilities) const
{
  Extent e;
  const double r = ped.radius > 0.0f ? static_cast<double>(ped.radius) : 0.25;
  e.add(r, r);
  e.add(-r, 0.0);
  const double half_length = 0.5 * abilities.footprint_length;  // humansim centres the capsule
  e.add(half_length, 0.0);
  e.add(-half_length, 0.0);
  if (abilities.cane_reach > 0.0) {
    e.add(abilities.cane_reach, 0.5 * abilities.cane_width);
  }
  const auto & pose = ped.pose;
  const double yaw = yawOf(pose.orientation);
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  for (const auto & q : ped.device.footprint) {  // the posed aid, in the frame of the pose
    const double dx = q.x - pose.position.x;
    const double dy = q.y - pose.position.y;
    e.add(dx * c + dy * s, -dx * s + dy * c);
  }
  return e;
}

ZoneParams SocialCostLayer::zoneFor(
  const Abilities & abilities, const Extent & extent, double /*x*/, double /*y*/, double vx,
  double vy) const
{
  // the worst case: the robot driving straight at them at its top speed while they walk on, so
  // the gap closes at robot_speed + their speed; a property of the person and the robot, not of
  // where the robot happens to be (the zone does not shrink as the robot slows down or passes)
  const double speed = std::hypot(vx, vy);
  const double closing = robot_speed_ + speed;
  // the time they need: react, then move their footprint aside past the robot's half-width and
  // the side margin
  double robot_half_width = robot_half_width_;
  if (robot_half_width < 0.0) {
    robot_half_width = layered_costmap_ != nullptr ? layered_costmap_->getInscribedRadius() : 0.25;
  }
  const double clear = extent.half_width + robot_half_width + side_margin_;
  const double move = moveTime(
    clear, abilities.max_speed, abilities.turn_rate, abilities.turns_to_move_sideways);
  const double h = hardship(
    abilities.notices ? abilities.sense_range : 0.0, closing, abilities.reaction_time, move,
    abilities.yields);
  return hardshipZone(
    h, speed, abilities.reaction_time, extent.half_width, front_margin_, back_margin_,
    side_margin_, path_ahead_, min_peak_, zone_shape_, zone_cutoff_);
}

AidShape SocialCostLayer::aidShape(
  const arena_people_msgs::msg::Pedestrian & ped, const Abilities & abilities) const
{
  AidShape shape;
  for (const auto & q : ped.device.footprint) {  // the posed aid, in the frame of the pose
    shape.emplace_back(q.x, q.y);
  }
  if (shape.size() >= 3) {
    return shape;
  }
  shape.clear();
  const auto & pose = ped.pose;
  const double yaw = yawOf(pose.orientation);
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const auto rect = [&](double u0, double u1, double hw) {
      AidShape r;
      for (const auto & [u, v] : {std::pair{u0, -hw}, {u1, -hw}, {u1, hw}, {u0, hw}}) {
        r.emplace_back(pose.position.x + c * u - s * v, pose.position.y + s * u + c * v);
      }
      return r;
    };
  const double r = ped.radius > 0.0f ? static_cast<double>(ped.radius) : 0.25;
  if (abilities.cane_reach > 0.0) {  // the sweep ahead of the body
    return rect(r * 0.5, abilities.cane_reach, 0.5 * abilities.cane_width);
  }
  if (abilities.footprint_length > 0.0) {  // rollator, walking frame, wheelchair: the capsule
    return rect(-0.5 * abilities.footprint_length, 0.5 * abilities.footprint_length, r);
  }
  if (!abilities.aid.empty()) {  // an aid without an outline (an IV stand): the disk it widens
    return rect(-r, r, r);
  }
  return shape;
}

std::vector<AnisotropicBody> SocialCostLayer::capabilityBodies(
  const arena_people_msgs::msg::PedestrianFrame & peds, std::vector<bool> & covered,
  std::vector<int32_t> & pushes, std::vector<AidShape> * aids)
{
  if (aids != nullptr) {
    aids->clear();
  }
  std::vector<arena_people_msgs::msg::Pedestrian> list;
  list.reserve(peds.id.size());
  for (size_t idx = 0; idx < peds.id.size(); ++idx) {
    list.push_back(rowOf(peds, idx));
  }
  std::vector<bool> chair(list.size(), false);
  for (size_t idx = 0; idx < list.size(); ++idx) {
    chair[idx] = isAnisotropic(list[idx].agent_type);
    const auto & type = list[idx].agent_type;
    if (!classes_.abilities(type).resolved && warned_types_.insert(type).second) {
      if (auto node = node_.lock()) {
        RCLCPP_WARN(
          node->get_logger(), "SocialCostLayer '%s': cannot read agent type '%s' (or a type it "
          "extends), taking a typical adult's abilities", name_.c_str(), type.c_str());
      }
    }
  }
  covered.assign(list.size(), false);
  pushes.clear();
  std::vector<AnisotropicBody> bodies;

  // a pushed pair is one body, from the pusher's back to the chair's front; the pusher sees and
  // steers, the chair limits how fast they can swerve
  for (const auto & group : interactionGroups(peds)) {
    if (static_cast<int>(group.interaction_type) != push_interaction_type_ ||
      group.members.size() != 2 || chair[group.members[0]] == chair[group.members[1]])
    {
      continue;
    }
    const size_t rider = chair[group.members[0]] ? group.members[0] : group.members[1];
    const size_t pusher = rider == group.members[0] ? group.members[1] : group.members[0];
    const auto & r = list[rider];
    const auto & q = list[pusher];
    const double yaw = yawOf(r.pose.orientation);
    const Abilities & chair_abilities = classes_.abilities(r.agent_type);
    Abilities abilities = classes_.abilities(q.agent_type);  // the pusher senses and decides
    abilities.max_speed = std::min(abilities.max_speed, chair_abilities.max_speed);
    abilities.turn_rate = chair_abilities.turn_rate;  // the chair turns the pair
    abilities.turns_to_move_sideways = true;
    Extent extent = extentOf(r, chair_abilities);
    const double dx = q.pose.position.x - r.pose.position.x;
    const double dy = q.pose.position.y - r.pose.position.y;
    const double pr = q.radius > 0.0f ? static_cast<double>(q.radius) : 0.25;
    extent.add(dx * std::cos(yaw) + dy * std::sin(yaw) - pr, 0.0);
    extent.half_width = std::max(extent.half_width, pr);
    const double cx = r.pose.position.x;
    const double cy = r.pose.position.y;
    ZoneParams zone = zoneFor(abilities, extent, cx, cy, r.twist.linear.x, r.twist.linear.y);
    // the chair's front swings this far to either side when the pair turns
    if (chair_turn_sweep_) {
      zone.half_width =
        std::max(zone.half_width, extent.front + chair_turn_lead_ * speedOf(r));
    }
    bodies.push_back({cx + extent.front * std::cos(yaw), cy + extent.front * std::sin(yaw), yaw,
        extent.front + extent.back, speedOf(r), anisotropic_params_, true, zone});
    if (aids != nullptr) {
      aids->push_back(aidShape(r, chair_abilities));
    }
    covered[rider] = true;
    covered[pusher] = true;
    pushes.push_back(group.interaction_id);
  }
  for (size_t idx = 0; idx < list.size(); ++idx) {
    if (covered[idx]) {
      continue;
    }
    const auto & ped = list[idx];
    const Abilities & abilities = classes_.abilities(ped.agent_type);
    const Extent extent = extentOf(ped, abilities);
    const double yaw = yawOf(ped.pose.orientation);
    const double x = ped.pose.position.x;
    const double y = ped.pose.position.y;
    ZoneParams zone = zoneFor(abilities, extent, x, y, ped.twist.linear.x, ped.twist.linear.y);
    if (chair_turn_sweep_ && chair[idx]) {  // a self-propelled chair sweeps its front reach turning
      zone.half_width = std::max(zone.half_width, extent.front + chair_turn_lead_ * speedOf(ped));
    }
    bodies.push_back({x + extent.front * std::cos(yaw), y + extent.front * std::sin(yaw), yaw,
        extent.front + extent.back, speedOf(ped), anisotropic_params_, true, zone});
    if (aids != nullptr) {
      AidShape aid = aidShape(ped, abilities);
      if (!aid.empty()) {
        aids->push_back(std::move(aid));
      }
    }
    covered[idx] = true;
  }
  return bodies;
}

unsigned char SocialCostLayer::toCellCost(double normalized_cost) const
{
  const double scaled = std::clamp(normalized_cost * cost_scale_ + cost_bias_, 0.0, 1.0);
  return static_cast<unsigned char>(scaled * max_cost_value_);
}

void SocialCostLayer::pedestriansCallback(
  const arena_people_msgs::msg::PedestrianFrame::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(peds_mutex_);
  latest_peds_ = msg;
  if (auto node = node_.lock()) {
    last_peds_arrival_ = node->now();
  }
  if (!logged_first_message_) {
    logged_first_message_ = true;
    if (auto node = node_.lock()) {
      RCLCPP_INFO(
        node->get_logger(), "SocialCostLayer '%s': first PedestrianFrame message received (%zu "
        "pedestrian(s)) on '%s'", name_.c_str(), msg->id.size(),
        peds_sub_->get_topic_name());
    }
  }
}

arena_people_msgs::msg::PedestrianFrame::SharedPtr SocialCostLayer::currentPedestrians()
{
  arena_people_msgs::msg::PedestrianFrame::SharedPtr peds;
  rclcpp::Time arrival;
  {
    std::lock_guard<std::mutex> lock(peds_mutex_);
    peds = latest_peds_;
    arrival = last_peds_arrival_;
  }
  if (!peds) {
    return nullptr;
  }
  if (auto node = node_.lock()) {
    const double age = (node->now() - arrival).seconds();
    if (age > stale_timeout_s_) {
      RCLCPP_WARN_THROTTLE(
        node->get_logger(), *node->get_clock(), 5000,
        "SocialCostLayer '%s': pedestrians last arrived %.1f s ago, past stale_timeout %.1f s, "
        "painting nothing", name_.c_str(), age, stale_timeout_s_);
      return nullptr;
    }
  }
  return peds;
}

void SocialCostLayer::updateBounds(
  double /*robot_x*/, double /*robot_y*/, double /*robot_yaw*/,
  double * min_x, double * min_y, double * max_x, double * max_y)
{
  if (!enabled_) {
    return;
  }
  Box box{};
  if (const auto peds = currentPedestrians()) {
    std::vector<bool> covered;
    std::vector<int32_t> pushes;
    const auto bodies = capability_zones_ ? capabilityBodies(*peds, covered, pushes) :
      anisotropicBodies(*peds, covered, pushes);
    for (const auto & body : bodies) {
      box = unionBox(
        box, bodyBox(
          body, body.hardship ? zoneReach(body.zone) : anisotropicReach(body.params, body.speed)));
    }
    for (size_t idx = 0; idx < peds->id.size(); ++idx) {
      if (covered[idx]) {
        continue;
      }
      const double px = peds->position[3 * idx];
      const double py = peds->position[3 * idx + 1];
      box = unionBox(box, segmentBox(px, py, px, py, reach_));
    }
    for (const auto & group : interactionGroups(*peds)) {
      if (interactionWeight(group.interaction_type) <= 0.0 ||
        std::find(pushes.begin(), pushes.end(), group.interaction_id) != pushes.end())
      {
        continue;
      }
      for (size_t a = 0; a < group.members.size(); ++a) {
        for (size_t b = a + 1; b < group.members.size(); ++b) {
          const size_t ia = group.members[a];
          const size_t ib = group.members[b];
          box = unionBox(
            box, segmentBox(
              peds->position[3 * ia], peds->position[3 * ia + 1],
              peds->position[3 * ib], peds->position[3 * ib + 1], group_extra_radius_));
        }
      }
    }
  }

  const Box request = unionBox(box, last_box_);
  last_box_ = box;
  *min_x = std::min(*min_x, request.min_x);
  *min_y = std::min(*min_y, request.min_y);
  *max_x = std::max(*max_x, request.max_x);
  *max_y = std::max(*max_y, request.max_y);
}

void SocialCostLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid, int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_) {
    return;
  }

  const auto peds = currentPedestrians();
  if (!peds || peds->id.empty()) {
    return;
  }

  min_i = std::max(0, min_i);
  min_j = std::max(0, min_j);
  max_i = std::min(static_cast<int>(master_grid.getSizeInCellsX()), max_i);
  max_j = std::min(static_cast<int>(master_grid.getSizeInCellsY()), max_j);
  if (min_i >= max_i || min_j >= max_j) {
    return;
  }

  // what this layer alone paints, published on <layer>/zones for RViz and figures
  const unsigned int size_x = master_grid.getSizeInCellsX();
  const unsigned int size_y = master_grid.getSizeInCellsY();
  std::vector<unsigned char> mine(static_cast<size_t>(size_x) * size_y, 0);
  const auto raise_cell = [&](int i, int j, unsigned char cell_cost) {
      unsigned char & own = mine[static_cast<size_t>(j) * size_x + i];
      own = std::max(own, cell_cost);
      const unsigned char existing = master_grid.getCost(i, j);
      if (existing == nav2_costmap_2d::NO_INFORMATION || cell_cost > existing) {
        master_grid.setCost(i, j, cell_cost);
      }
    };
  const auto raise = [&](int i, int j, double cost) {raise_cell(i, j, toCellCost(cost));};

  std::vector<bool> covered;
  std::vector<int32_t> pushes;
  std::vector<AidShape> aids;
  const auto bodies = capability_zones_ ?
    capabilityBodies(*peds, covered, pushes, &aids) :
    anisotropicBodies(*peds, covered, pushes);
  for (const auto & body : bodies) {
    const CellWindow w = cellWindow(
      master_grid, bodyBox(
        body, body.hardship ? zoneReach(body.zone) : anisotropicReach(body.params, body.speed)),
      min_i, min_j, max_i, max_j);
    for (int j = w.j0; j < w.j1; ++j) {
      for (int i = w.i0; i < w.i1; ++i) {
        double wx, wy;
        master_grid.mapToWorld(i, j, wx, wy);
        const BodyOffset o = bodyOffset(wx, wy, body.fx, body.fy, body.yaw, body.length);
        if (body.hardship) {  // C_max times the zone: peak and reach set by the hardship
          const double cost = zoneCost(o, body.zone);
          if (cost > 0.0) {
            raise_cell(i, j,
                static_cast<unsigned char>(std::clamp(cost, 0.0, 1.0) * max_cost_value_));
          }
          continue;
        }
        const double cost = anisotropicCost(o, body.params, body.speed);
        if (cost > 0.0) {
          raise(i, j, cost);
        }
      }
    }
  }

  // aids: touching one is costly whatever the person can do
  const unsigned char aid_cell = static_cast<unsigned char>(
    std::clamp(aid_cost_, 0.0, 1.0) * max_cost_value_);
  for (const auto & aid : aids) {
    Box box{};
    for (const auto & [ax, ay] : aid) {
      box = unionBox(box, segmentBox(ax, ay, ax, ay, 0.0));
    }
    const CellWindow w = cellWindow(master_grid, box, min_i, min_j, max_i, max_j);
    for (int j = w.j0; j < w.j1; ++j) {
      for (int i = w.i0; i < w.i1; ++i) {
        double wx, wy;
        master_grid.mapToWorld(i, j, wx, wy);
        if (insidePolygon(aid, wx, wy)) {
          raise_cell(i, j, aid_cell);
        }
      }
    }
  }

  for (size_t idx = 0; idx < peds->id.size(); ++idx) {
    if (covered[idx]) {
      continue;
    }
    const double px = peds->position[3 * idx];
    const double py = peds->position[3 * idx + 1];
    const uint8_t animation_state = peds->animation_state[idx];
    const CellWindow w = cellWindow(
      master_grid, segmentBox(px, py, px, py, reach_), min_i, min_j, max_i, max_j);

    const double clip_r2 = personal_space_radius_ * personal_space_radius_;

    for (int j = w.j0; j < w.j1; ++j) {
      for (int i = w.i0; i < w.i1; ++i) {
        double wx, wy;
        master_grid.mapToWorld(i, j, wx, wy);
        const double dx = wx - px;
        const double dy = wy - py;
        if (dx * dx + dy * dy > clip_r2) {
          continue;
        }
        raise(
          i, j, personalSpaceCost(
            dx, dy, personalSpaceSigma(animation_state),
            personalSpaceAmplitude(animation_state), personal_space_params_.shape));
      }
    }
  }

  for (const auto & group : interactionGroups(*peds)) {
    const double weight = interactionWeight(group.interaction_type);
    if (weight <= 0.0 ||
      std::find(pushes.begin(), pushes.end(), group.interaction_id) != pushes.end())
    {
      continue;
    }
    const auto & members = group.members;
    for (size_t a = 0; a < members.size(); ++a) {
      for (size_t b = a + 1; b < members.size(); ++b) {
        const double ax = peds->position[3 * members[a]];
        const double ay = peds->position[3 * members[a] + 1];
        const double bx = peds->position[3 * members[b]];
        const double by = peds->position[3 * members[b] + 1];
        const CellWindow w = cellWindow(
          master_grid, segmentBox(ax, ay, bx, by, group_extra_radius_),
          min_i, min_j, max_i, max_j);

        const double clip_r2 = group_extra_radius_ * group_extra_radius_;

        for (int j = w.j0; j < w.j1; ++j) {
          for (int i = w.i0; i < w.i1; ++i) {
            double wx, wy;
            master_grid.mapToWorld(i, j, wx, wy);
            if (pointToSegmentDistSq(wx, wy, ax, ay, bx, by) > clip_r2) {
              continue;
            }
            raise(i, j,
                groupBetweenCost(wx, wy, ax, ay, bx, by, weight, group_sigma_,
                falloff_shape_));
          }
        }
      }
    }
  }

  if (zones_pub_ && zones_pub_->is_activated()) {
    auto node = node_.lock();
    const rclcpp::Time now = node ? node->now() : rclcpp::Time(0, 0, RCL_ROS_TIME);
    if (zones_stamp_.nanoseconds() == 0 || (now - zones_stamp_).seconds() >= 0.25) {
      zones_stamp_ = now;
      zones_msg_.header.stamp = now;
      zones_msg_.header.frame_id = layered_costmap_->getGlobalFrameID();
      zones_msg_.info.resolution = master_grid.getResolution();
      zones_msg_.info.width = size_x;
      zones_msg_.info.height = size_y;
      zones_msg_.info.origin.position.x = master_grid.getOriginX();
      zones_msg_.info.origin.position.y = master_grid.getOriginY();
      zones_msg_.info.origin.orientation.w = 1.0;
      zones_msg_.data.resize(mine.size());
      for (size_t k = 0; k < mine.size(); ++k) {  // 0..252 -> 0..99, as nav2 scales costmaps
        zones_msg_.data[k] = static_cast<int8_t>(mine[k] * 99 / 252);
      }
      zones_pub_->publish(zones_msg_);
    }
  }
}

void SocialCostLayer::reset()
{
  std::lock_guard<std::mutex> lock(peds_mutex_);
  latest_peds_.reset();
}

}  // namespace arena_social_cost_layer

PLUGINLIB_EXPORT_CLASS(arena_social_cost_layer::SocialCostLayer, nav2_costmap_2d::Layer)
