#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arena_people_msgs/msg/pedestrian.hpp"
#include "arena_people_msgs/msg/pedestrian_frame.hpp"
#include "arena_social_cost_layer/agent_class.hpp"
#include "arena_social_cost_layer/cost_math.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp_lifecycle/lifecycle_publisher.hpp"
#include "rclcpp/rclcpp.hpp"

namespace arena_social_cost_layer
{

/// The ground outline of an aid (cane sweep, walking frame, rollator, IV stand, wheelchair),
/// painted at aid_cost: touching it is costly whatever the person can do.
using AidShape = std::vector<std::pair<double, double>>;

/// A wheelchair, a wheelchair and its pusher, or (capability_zones) any pedestrian, painted with an
/// anisotropic cost instead of a personal-space disk: the body spans `length` m behind its front
/// point (fx, fy) along heading yaw; `params` shape the wheelchair zone, `zone` the hardship zone.
struct AnisotropicBody
{
  double fx;
  double fy;
  double yaw;
  double length;
  double speed;
  AnisotropicParams params;
  bool hardship = false;  // painted with `zone` (zoneCost) instead of `params`
  ZoneParams zone{};
};

/// Nav2 costmap layer painting personal-space and interaction-group cost from arena_peds.
class SocialCostLayer : public nav2_costmap_2d::Layer
{
public:
  SocialCostLayer() = default;

  void onInitialize() override;
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;
  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid, int min_i, int min_j, int max_i, int max_j) override;
  void reset() override;
  void onFootprintChanged() override {}
  void activate() override;
  void deactivate() override;
  bool isClearable() override {return false;}

private:
  void pedestriansCallback(const arena_people_msgs::msg::PedestrianFrame::SharedPtr msg);

  /// Latest roster, nullptr when none was received or it is older than stale_timeout.
  arena_people_msgs::msg::PedestrianFrame::SharedPtr currentPedestrians();

  /// Wheelchairs and pushed pairs of a roster, the pedestrians they cover marked in `covered`, the
  /// interaction ids they paint instead of a capsule in `pushes`.
  std::vector<AnisotropicBody> anisotropicBodies(
    const arena_people_msgs::msg::PedestrianFrame & peds, std::vector<bool> & covered,
    std::vector<int32_t> & pushes);

  /// Whether a pedestrian's ground-truth class (its agent type's interaction_class) takes the
  /// anisotropic cost.
  bool isAnisotropic(const std::string & agent_type);

  /// capability_zones: every pedestrian (and every pushed pair, as one body) painted with their
  /// hardship zone, the pedestrians covered marked in `covered`, the pushes in `pushes`, the aid
  /// outlines in `aids` when given.
  std::vector<AnisotropicBody> capabilityBodies(
    const arena_people_msgs::msg::PedestrianFrame & peds, std::vector<bool> & covered,
    std::vector<int32_t> & pushes, std::vector<AidShape> * aids = nullptr);

  /// The aid outline of a pedestrian, empty when they carry none: the posed outline from the
  /// message when there is one, else the type's cane sweep, footprint capsule or body disk.
  AidShape aidShape(
    const arena_people_msgs::msg::Pedestrian & ped,
    const Abilities & abilities) const;

  /// A person's footprint in their own frame: the body disk, the footprint capsule of their type,
  /// the cane rectangle they sweep and the outline of the aid they hold.
  Extent extentOf(
    const arena_people_msgs::msg::Pedestrian & ped,
    const Abilities & abilities) const;

  /// Zone of a person at (x, y) heading yaw and moving at (vx, vy), with footprint `extent`.
  ZoneParams zoneFor(
    const Abilities & abilities, const Extent & extent, double x, double y, double vx,
    double vy) const;

  /// Maps a normalized cost through cost_scale_ and cost_bias_ onto [0, max_cost_value_].
  unsigned char toCellCost(double normalized_cost) const;

  rclcpp::Subscription<arena_people_msgs::msg::PedestrianFrame>::SharedPtr peds_sub_;
  arena_people_msgs::msg::PedestrianFrame::SharedPtr latest_peds_;
  std::mutex peds_mutex_;

  std::string peds_topic_{"arena_peds"};
  double personal_space_radius_{1.0};
  double personal_space_sigma_{0.35};
  double group_extra_radius_{1.0};
  double group_sigma_{0.4};
  double falloff_shape_{2.0};
  unsigned char max_cost_value_{200};
  double stale_timeout_s_{1.0};
  double cost_scale_{1.0};
  double cost_bias_{0.0};
  bool logged_first_message_{false};
  rclcpp::Time last_peds_arrival_{0, 0, RCL_ROS_TIME};

  PersonalSpaceParams personal_space_params_{};
  AnisotropicParams anisotropic_params_{};
  std::vector<std::string> anisotropic_classes_{"wheelchair"};
  bool capability_zones_{false};
  // hardship zones (README: every symbol and its source)
  double front_margin_{0.45};  // m_f: Hall's intimate distance, 18 in (Hall 1966)
  double back_margin_{0.30};  // m_b
  double side_margin_{0.30};  // m_s: side clearance between passing walkers
  double path_ahead_{1.5};  // L: path kept free ahead of someone who cannot get out of the way
  double min_peak_{0.7};  // A_min: peak cost (share of the maximum) at hardship 0
  double zone_shape_{4.0};  // k: steepness of the edge
  double zone_cutoff_{2.0};  // reaches past which nothing is painted
  // a wheelchair (self-propelled or pushed) turns about its axle, so its frame sweeps a circle
  // as wide as its front reach: its zone is at least that wide on each side (off: its width)
  bool chair_turn_sweep_{false};
  // s: with the sweep on, a moving chair's zone also widens by its speed times this, the sideways
  // ground a chair covers once it starts to turn (0: the sweep alone)
  double chair_turn_lead_{0.0};
  double robot_half_width_{-1.0};  // b_r, m; < 0: the costmap's inscribed radius
  double robot_speed_{0.5};  // v_r, m/s: the robot's top speed (the expert drives at 0.5)
  double aid_cost_{1.0};  // share of max_cost_value painted on an aid's outline
  // the layer's own cost, published on <layer>/zones for RViz and figures
  rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr zones_pub_;
  nav_msgs::msg::OccupancyGrid zones_msg_;
  rclcpp::Time zones_stamp_{0, 0, RCL_ROS_TIME};
  int push_interaction_type_{13};  // humansim InteractionType.PUSH_WHEELCHAIR
  AgentClassResolver classes_{};
  std::unordered_set<std::string> warned_types_{};
  std::vector<double> interaction_weights_{};

  double interactionWeight(uint8_t interaction_type) const;
  double personalSpaceSigma(uint8_t animation_state) const;
  double personalSpaceAmplitude(uint8_t animation_state) const;
  double reach_{std::max(personal_space_radius_, group_extra_radius_)};
  Box last_box_{};
};

}  // namespace arena_social_cost_layer
