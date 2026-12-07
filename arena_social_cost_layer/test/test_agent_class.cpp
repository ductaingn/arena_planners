#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "arena_social_cost_layer/agent_class.hpp"

using arena_social_cost_layer::Abilities;
using arena_social_cost_layer::AgentClassResolver;

namespace fs = std::filesystem;

class AgentClassTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    dir_ = fs::temp_directory_path() / ("agent_class_" + std::to_string(::getpid()));
    fs::create_directories(dir_ / "builtin");
    write("builtin/adult.yaml", "name: adult\n");
    write("builtin/wheelchair_manual.yaml",
      "name: wheelchair_manual\nextends: adult\ninteraction_class: wheelchair\n");
    write("builtin/caregiver.yaml", "name: caregiver\nextends: adult\n");
  }

  void TearDown() override {fs::remove_all(dir_);}

  std::string write(const std::string & rel, const std::string & text)
  {
    std::ofstream(dir_ / rel) << text;
    return (dir_ / rel).string();
  }

  std::string builtin() const {return (dir_ / "builtin").string();}

  fs::path dir_;
};

TEST_F(AgentClassTest, BuiltinNamesReadTheirClass)
{
  AgentClassResolver r{builtin()};
  EXPECT_EQ(r.interactionClass("wheelchair_manual"), "wheelchair");
  EXPECT_EQ(r.interactionClass("caregiver"), "");
  EXPECT_FALSE(r.unresolved("caregiver"));
  EXPECT_EQ(r.interactionClass(""), "") << "empty is adult";
  EXPECT_FALSE(r.unresolved(""));
}

TEST_F(AgentClassTest, AScenarioTypeInheritsTheClassThroughExtends)
{
  AgentClassResolver r{builtin()};
  const auto rider = write("rider_a.yaml",
    "name: rider_a\nextends: wheelchair_manual\nmode: behavior_tree\n");
  const auto nurse = write("nurse_a.yaml", "name: nurse_a\nextends: caregiver\n");
  EXPECT_EQ(r.interactionClass(rider), "wheelchair");
  EXPECT_EQ(r.interactionClass(nurse), "");
  EXPECT_FALSE(r.unresolved(nurse));
}

TEST_F(AgentClassTest, TheTypesOwnClassWinsOverItsParents)
{
  AgentClassResolver r{builtin()};
  const auto walker = write("walker.yaml",
    "name: walker\nextends: wheelchair_manual\ninteraction_class: pedestrian\n");
  EXPECT_EQ(r.interactionClass(walker), "pedestrian");
}

TEST_F(AgentClassTest, UnreadableTypesAndCyclesAreUnresolved)
{
  AgentClassResolver r{builtin()};
  EXPECT_EQ(r.interactionClass("no_such_type"), "");
  EXPECT_TRUE(r.unresolved("no_such_type"));
  const auto missing = (dir_ / "missing.yaml").string();
  EXPECT_EQ(r.interactionClass(missing), "");
  EXPECT_TRUE(r.unresolved(missing));
  write("builtin/loop_a.yaml", "name: loop_a\nextends: loop_b\n");
  write("builtin/loop_b.yaml", "name: loop_b\nextends: loop_a\n");
  EXPECT_EQ(r.interactionClass("loop_a"), "");
  EXPECT_TRUE(r.unresolved("loop_a"));
}

TEST_F(AgentClassTest, NoBuiltinDirResolvesOnlyPathsWithTheirOwnClass)
{
  AgentClassResolver r{""};
  const auto own = write("own.yaml", "name: own\ninteraction_class: wheelchair\n");
  EXPECT_EQ(r.interactionClass(own), "wheelchair");
  EXPECT_EQ(r.interactionClass("wheelchair_manual"), "");
  EXPECT_TRUE(r.unresolved("wheelchair_manual"));
}

TEST_F(AgentClassTest, AbilitiesFollowExtendsAndMergePerceptionKeyByKey)
{
  AgentClassResolver r{builtin()};
  write("builtin/elder.yaml",
    "name: elder\nextends: adult\nmax_acceleration: {mean: 1.0, std: 0.1}\n"
    "perception:\n  vision_range: {mean: 4.0, std: 0.8}\n  vision_fov: 140\n"
    "local_planner_params:\n  relaxation_time: {mean: 0.8, std: 0.1}\n");
  write("builtin/patient_walking_frame.yaml",
    "name: patient_walking_frame\nextends: elder\nmax_acceleration: {mean: 0.3, std: 0.05}\n"
    "max_velocity: {mean: 0.25, std: 0.03}\npivot_angular_velocity: {mean: 0.4, std: 0.05}\n"
    "locomotion:\n  kinematics: along_heading\n  footprint_length: 0.95\n"
    "perception:\n  robot_response: halt\n"
    "device: {kind: walking_frame, bone: prop}\n");
  const Abilities & frame = r.abilities("patient_walking_frame");
  EXPECT_DOUBLE_EQ(frame.sense_range, 4.0) << "the elder's sight survives the child's perception";
  EXPECT_DOUBLE_EQ(frame.reaction_time, 0.8);
  EXPECT_DOUBLE_EQ(frame.accel, 0.3);
  EXPECT_DOUBLE_EQ(frame.footprint_length, 0.95);
  EXPECT_TRUE(frame.notices);
  EXPECT_FALSE(frame.steps_aside) << "halts for robots instead";
  EXPECT_EQ(frame.aid, "walking_frame");
  EXPECT_DOUBLE_EQ(frame.max_speed, 0.25);
  EXPECT_DOUBLE_EQ(frame.turn_rate, 0.4);
  EXPECT_TRUE(frame.turns_to_move_sideways) << "a frame user turns to move sideways";
  EXPECT_FALSE(r.abilities("").turns_to_move_sideways) << "a typical adult sidesteps";
  EXPECT_EQ(r.abilities("").aid, "") << "a typical adult carries none";
  const Abilities & adult = r.abilities("");
  EXPECT_DOUBLE_EQ(adult.sense_range, 5.0) << "humansim's default sight";
  EXPECT_DOUBLE_EQ(adult.reaction_time, 0.5);
  EXPECT_DOUBLE_EQ(adult.accel, 1.5);
  EXPECT_TRUE(adult.steps_aside);
}

TEST_F(AgentClassTest, ACaneUserSensesByTheCaneAndASwapReadsTheFileItIsGiven)
{
  AgentClassResolver r{builtin()};
  write("builtin/blind_white_cane.yaml",
    "name: blind_white_cane\nextends: adult\nperception:\n  vision_range: 0.0\n"
    "  proximity_sense: 0.0\n  cane_reach: 1.05\n  cane_width: 0.6\n  robot_response: halt\n");
  const Abilities & cane = r.abilities("blind_white_cane");
  EXPECT_DOUBLE_EQ(cane.sense_range, 1.05);
  EXPECT_DOUBLE_EQ(cane.cane_width, 0.6);
  EXPECT_FALSE(cane.steps_aside);
  // the footprint swap: same type, a typical adult's perception and avoidance
  const auto swap = write("fp_whitecane.yaml",
    "name: fp\nextends: blind_white_cane\nperception:\n  vision_range: {mean: 5.0, std: 0.0}\n"
    "  proximity_sense: 1.0\n  cane_reach: 0.0\n  cane_width: 0.0\n  robot_response: avoid\n");
  const Abilities & fp = r.abilities(swap);
  EXPECT_DOUBLE_EQ(fp.sense_range, 5.0);
  EXPECT_DOUBLE_EQ(fp.cane_reach, 0.0);
  EXPECT_TRUE(fp.steps_aside);
}

TEST_F(AgentClassTest, RobotAwarenessDecidesWhetherTheyNoticeAndYield)
{
  AgentClassResolver r{builtin()};
  const auto blind = write("blind.yaml", "name: b\nperception:\n  robot_awareness: blind\n");
  const auto stubborn = write("ny.yaml",
    "name: n\nperception:\n  robot_awareness: not_yielding\n");
  const auto late = write("late.yaml",
    "name: l\nperception:\n  vision_range: {mean: 5.0, std: 0.5}\n"
    "  robot_awareness: {detection: -2}\n");
  const auto mixture = write("mix.yaml",
    "name: m\nperception:\n  robot_awareness: [{awareness: blind, weight: 1}]\n");
  EXPECT_FALSE(r.abilities(blind).notices);
  EXPECT_TRUE(r.abilities(stubborn).notices);
  EXPECT_FALSE(r.abilities(stubborn).steps_aside);
  EXPECT_DOUBLE_EQ(r.abilities(late).sense_range, 4.0) << "two sigmas of sight later";
  EXPECT_TRUE(r.abilities(mixture).notices) << "a mixture is read as normal";
}

TEST_F(AgentClassTest, AnUnreadableTypeGivesATypicalAdult)
{
  AgentClassResolver r{builtin()};
  const Abilities & missing = r.abilities((dir_ / "missing.yaml").string());
  EXPECT_FALSE(missing.resolved);
  EXPECT_DOUBLE_EQ(missing.sense_range, 5.0);
  write("builtin/loop_a.yaml", "name: loop_a\nextends: loop_b\n");
  write("builtin/loop_b.yaml", "name: loop_b\nextends: loop_a\n");
  EXPECT_TRUE(r.abilities("loop_a").notices) << "a cycle ends after the extends limit";
}
