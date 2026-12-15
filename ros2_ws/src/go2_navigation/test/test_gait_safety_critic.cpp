// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#include <memory>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "gtest/gtest.h"
#include "go2_navigation/execution_safety.hpp"
#include "go2_navigation/turn_recovery_search.hpp"
#include "dwb_core/exceptions.hpp"
#include "dwb_core/trajectory_critic.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "pluginlib/class_loader.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

class CriticCostmap : public nav2_costmap_2d::Costmap2DROS
{
public:
  CriticCostmap() : Costmap2DROS("gait_safety_test_costmap")
  {
    layered_costmap_ = std::make_unique<nav2_costmap_2d::LayeredCostmap>("odom", false, false);
    layered_costmap_->resizeMap(100, 100, 0.04, -2.0, -2.0);
    footprint_padding_ = 0.0;
    std::vector<geometry_msgs::msg::Point> footprint;
    for (const auto & xy : std::vector<std::pair<double, double>>{
        {0.45, 0.27}, {0.45, -0.27}, {-0.45, -0.27}, {-0.45, 0.27}})
    {
      geometry_msgs::msg::Point p; p.x = xy.first; p.y = xy.second;
      footprint.push_back(p);
    }
    setRobotFootprint(footprint);
  }
};

TEST(ExecutionAvoidance, BoundedStagesOpenAPivotWithoutEnteringUnobservedRear)
{
  using namespace go2_navigation;
  std::vector<ObstaclePoint> walls;
  for (double x=-.30;x<=.351;x+=.02) {
    walls.push_back({x,.26});walls.push_back({x,-.26});
  }
  const auto points_at=[&](RecoveryPose p) {
    auto points=walls;const double c=std::cos(p.yaw),s=std::sin(p.yaw);
    for (auto & q:points) {const double x=q.x-p.x,y=q.y-p.y;q.x=c*x+s*y;q.y=-s*x+c*y;}
    return points;
  };
  const auto edge=[&](RecoveryPose p,RecoveryMotion m) {
    if (m.speed<0.) {return false;}
    return execution_arc_clear(points_at(p),m.speed,0.,m.yaw_rate,.39,.185,m.duration);
  };
  const auto finish=[&](RecoveryPose p,double turn) {
    return execution_arc_clear(points_at(p),0.,0.,turn,.41,.205,1.);
  };
  EXPECT_FALSE(finish({},M_PI));
  for (double distance:{.12,.20,.28}) {EXPECT_FALSE(finish({distance,0.,0.},M_PI));}
  const auto path=search_turn_recovery(M_PI,edge,finish,100.);
  ASSERT_GE(path.size(),2u);ASSERT_LE(path.size(),3u);
  RecoveryPose pose;
  for (const auto & motion:path) {
    EXPECT_GE(motion.speed,0.);EXPECT_TRUE(edge(pose,motion));pose=recovery_endpoint(pose,motion);
  }
  EXPECT_TRUE(finish(pose,std::remainder(M_PI-pose.yaw,2.*M_PI)));
  EXPECT_LE(std::hypot(pose.x,pose.y),.85);
  EXPECT_TRUE(search_turn_recovery(M_PI,[](auto,auto){return false;},finish).empty());
}

TEST(ExecutionAvoidance, MeasuredRearFloorEnablesVisibilityWithoutErasingObstacleChecks)
{
  go2_navigation::ExecutionContext c;c.enabled=c.ready=true;c.half_length=.38;c.half_width=.175;
  EXPECT_FALSE(c.allows(-.24,0.,0.));
  for (double y=-1.8;y<=1.81;y+=.05) {c.observed_rays.push_back({-2.,y});}
  EXPECT_TRUE(c.reverse_observed(.8));EXPECT_TRUE(c.allows(-.24,0.,0.));
  c.points={{-.40,0.}};
  EXPECT_FALSE(c.allows(-.24,0.,0.));
  c.points.clear();c.observed_rays.clear();EXPECT_FALSE(c.allows(-.24,0.,0.));
}

TEST(GaitSafetyCritics, SoftCornerCostDoesNotCloseADoorButHardCollisionStillRejects)
{
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  auto node = std::make_shared<nav2_util::LifecycleNode>("footprint_critic_test");
  auto map = std::make_shared<CriticCostmap>();
  pluginlib::ClassLoader<dwb_core::TrajectoryCritic> loader("dwb_core", "dwb_core::TrajectoryCritic");
  auto original = loader.createSharedInstance("dwb_critics::ObstacleFootprintCritic");
  auto collision = loader.createSharedInstance("go2_navigation::CollisionFootprintCritic");
  original->initialize(node, "Original", "FollowPath", map);
  collision->initialize(node, "Collision", "FollowPath", map);
  geometry_msgs::msg::Pose2D pose, goal;
  nav_2d_msgs::msg::Twist2D velocity;
  nav_2d_msgs::msg::Path2D path;
  ASSERT_TRUE(original->prepare(pose, velocity, goal, path));
  ASSERT_TRUE(collision->prepare(pose, velocity, goal, path));
  auto * grid = map->getCostmap();
  for (unsigned int y = 0; y < 100; ++y) {
    for (unsigned int x = 0; x < 100; ++x) {grid->setCost(x, y, 252);}
  }
  dwb_msgs::msg::Trajectory2D trajectory;
  trajectory.poses.push_back(pose);
  EXPECT_GT(original->scoreTrajectory(trajectory), 0.0);
  EXPECT_DOUBLE_EQ(collision->scoreTrajectory(trajectory), original->scoreTrajectory(trajectory));
  for (unsigned int x = 40; x < 90; ++x) {
    grid->setCost(x, 59, nav2_costmap_2d::LETHAL_OBSTACLE);
    grid->setCost(x, 40, nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  for (double x = 0.0; x <= 1.4; x += 0.1) {
    geometry_msgs::msg::Pose2D p; p.x = x; path.poses.push_back(p);
  }
  ASSERT_TRUE(collision->prepare(pose, velocity, goal, path));
  EXPECT_DOUBLE_EQ(collision->scoreTrajectory(trajectory), 0.0);
  EXPECT_GT(collision->getScale(), 0.0);  // DWB must execute the hard checker.
  grid->setCost(50, 56, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_THROW(collision->scoreTrajectory(trajectory), dwb_core::IllegalTrajectoryException);
  grid->setCost(50, 56, nav2_costmap_2d::NO_INFORMATION);
  EXPECT_THROW(collision->scoreTrajectory(trajectory), dwb_core::IllegalTrajectoryException);
  trajectory.poses.front().x = 10.0;
  EXPECT_THROW(collision->scoreTrajectory(trajectory), dwb_core::IllegalTrajectoryException);
}

TEST(GaitSafetyCritics, EnforcesNearLimitsAndKeepsContinuityOnlyForTheSameGoal)
{
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  auto node = std::make_shared<nav2_util::LifecycleNode>("gait_velocity_critic_test");
  auto map = std::make_shared<CriticCostmap>();
  for (unsigned int x = 40; x < 90; ++x) {
    map->getCostmap()->setCost(x, 59, nav2_costmap_2d::LETHAL_OBSTACLE);
    map->getCostmap()->setCost(x, 40, nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  pluginlib::ClassLoader<dwb_core::TrajectoryCritic> loader("dwb_core", "dwb_core::TrajectoryCritic");
  auto critic = loader.createSharedInstance("go2_navigation::GaitSafetyCritic");
  critic->initialize(node, "GaitSafety", "FollowPath", map);
  geometry_msgs::msg::Pose2D pose, goal; goal.x = 2.0;
  nav_2d_msgs::msg::Twist2D velocity;
  nav_2d_msgs::msg::Path2D path;
  ASSERT_TRUE(critic->prepare(pose, velocity, goal, path));
  dwb_msgs::msg::Trajectory2D trajectory;
  trajectory.velocity.x = 0.26; trajectory.velocity.theta = 1.0;
  EXPECT_THROW(critic->scoreTrajectory(trajectory), dwb_core::IllegalTrajectoryException);
  trajectory.velocity.x = 0.169; trajectory.velocity.theta = 0.0;
  EXPECT_THROW(critic->scoreTrajectory(trajectory), dwb_core::IllegalTrajectoryException);
  trajectory.velocity.x = 0.26; trajectory.velocity.theta = 0.58;
  // The old 0.26 m/s pass is feasible but now unnecessarily slow; prefer
  // the requested 50%-of-cruise gait while preserving heading continuity.
  EXPECT_GT(critic->scoreTrajectory(trajectory), 0.0);
  trajectory.velocity.x = 0.40;
  EXPECT_DOUBLE_EQ(critic->scoreTrajectory(trajectory), 0.0);
  critic->debrief(trajectory.velocity);
  critic->reset();
  ASSERT_TRUE(critic->prepare(pose, velocity, goal, path));
  EXPECT_DOUBLE_EQ(critic->scoreTrajectory(trajectory), 0.0);
  trajectory.velocity.theta = -0.58;
  EXPECT_GT(critic->scoreTrajectory(trajectory), 1.0);
  goal.x = 3.0;
  ASSERT_TRUE(critic->prepare(pose, velocity, goal, path));
  EXPECT_DOUBLE_EQ(critic->scoreTrajectory(trajectory), 0.0);
}

TEST(GaitSafetyCritics, PureTurnCommitmentSurvivesReplansAndYieldsToAnActualBlockedSide)
{
  const char * domain=std::getenv("ROS_DOMAIN_ID");
  const char * local=std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || std::string(domain)!="86" || !local || std::string(local)!="1") {
    GTEST_SKIP() << "Synthetic safety topics require isolated localhost domain 86";
  }
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("turn_commitment_test");
  node->declare_parameter("FollowPath.GaitSafety.history_timeout",5.0);
  node->declare_parameter("FollowPath.execution_safety.enabled",true);
  node->declare_parameter("FollowPath.execution_safety.body_front",.38);
  node->declare_parameter("FollowPath.execution_safety.body_rear",.38);
  node->declare_parameter("FollowPath.execution_safety.body_half_width",.15);
  auto map=std::make_shared<CriticCostmap>();
  pluginlib::ClassLoader<dwb_core::TrajectoryCritic> loader("dwb_core","dwb_core::TrajectoryCritic");
  auto critic=loader.createSharedInstance("go2_navigation::GaitSafetyCritic");
  critic->initialize(node,"GaitSafety","FollowPath",map);
  const auto qos=rclcpp::SensorDataQoS().keep_last(1);
  auto raw=node->create_publisher<sensor_msgs::msg::LaserScan>("/scan_safety",qos);
  auto memory=node->create_publisher<sensor_msgs::msg::PointCloud2>("/safety/remembered_obstacles",qos);
  raw->on_activate();memory->on_activate();
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  auto publish=[&](bool blocked) {
      for (int i=0;i<50;++i) {
        sensor_msgs::msg::LaserScan scan;
        scan.header.frame_id=map->getBaseFrameID();scan.header.stamp=node->now();
        scan.range_min=.05;scan.range_max=5.5;raw->publish(scan);
        sensor_msgs::msg::PointCloud2 points;
        points.header.frame_id=map->getGlobalFrameID();points.header.stamp=node->now();
        points.height=1;points.width=blocked ? 1 : 0;points.point_step=8;
        points.row_step=points.width*8;points.fields.resize(2);
        for (int j=0;j<2;++j) {
          points.fields[j].name=j==0 ? "x" : "y";points.fields[j].offset=j*4;
          points.fields[j].datatype=7;points.fields[j].count=1;
        }
        if (blocked) {
          const float xy[2]={.32F,.22F};points.data.resize(8);
          std::memcpy(points.data.data(),xy,8);
        }
        memory->publish(points);executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    };
  geometry_msgs::msg::Pose2D pose,goal;goal.x=2.;
  nav_2d_msgs::msg::Twist2D velocity;nav_2d_msgs::msg::Path2D path;
  publish(false);
  ASSERT_TRUE(critic->prepare(pose,velocity,goal,path));
  dwb_msgs::msg::Trajectory2D turn;turn.velocity.theta=.56;
  EXPECT_NO_THROW(critic->scoreTrajectory(turn));critic->debrief(turn.velocity);
  critic->reset();ASSERT_TRUE(critic->prepare(pose,velocity,goal,path));
  turn.velocity.theta=-.56;
  EXPECT_THROW(critic->scoreTrajectory(turn),dwb_core::IllegalTrajectoryException);
  publish(true);ASSERT_TRUE(critic->prepare(pose,velocity,goal,path));
  // New evidence blocks the old left turn, so the safe right turn is released
  // immediately, before the two-second commitment has elapsed.
  EXPECT_NO_THROW(critic->scoreTrajectory(turn));
  turn.velocity.theta=.56;
  EXPECT_THROW(critic->scoreTrajectory(turn),dwb_core::IllegalTrajectoryException);
  executor.remove_node(node->get_node_base_interface());
}

TEST(ExecutionAvoidance, SoftApproachKeepsUsableGaitButPreservesHardStops)
{
  go2_navigation::ExecutionContext context;
  context.enabled = context.ready = true;
  context.half_length = .38; context.half_width = .15; context.scan_age = .20;
  auto obstacle = [&](double x) {
      context.raw = {{x, 0.}}; context.memory = context.raw; context.points = context.raw;
    };
  obstacle(.78);  // 40 cm beyond the front: gentle slowdown still exceeds .22 m/s.
  EXPECT_TRUE(context.allows(.26, 0., 0.));
  obstacle(.70);
  EXPECT_FALSE(context.allows(.22, 0., 0.));  // Reduction below the usable gait.
  obstacle(.48);  // Braking distance is occupied, regardless of soft slowdown.
  EXPECT_FALSE(context.allows(.26, 0., 0.));
  context.raw.clear();  // Remembered thin obstacles remain authoritative.
  EXPECT_FALSE(context.allows(.26, 0., 0.));
  context.minimum_translation = .255;
  obstacle(.78);
  EXPECT_FALSE(context.allows(.26, 0., 0.));
  context.minimum_translation = .22;
  context.raw.clear(); context.memory.clear(); context.points.clear();
  for (double x = -.5; x < 1.5; x += .04) {
    context.points.push_back({x, .25}); context.points.push_back({x, -.25});
  }
  context.raw = context.memory = context.points;
  EXPECT_TRUE(context.allows(.26, 0., 0.));  // Straight through a 50 cm corridor.
  EXPECT_FALSE(context.allows(.26, 0., .65));  // Body corner sweeps into a wall.
  context.ready = false;
  EXPECT_FALSE(context.allows(.26, 0., 0.));
}

TEST(ExecutionAvoidance, FactoryNearReturnIsCheckedBeforeSelectingWalkingAndPivotCommands)
{
  go2_navigation::ExecutionContext context;
  context.enabled=context.ready=true;
  context.half_length=.38;context.half_width=.175;context.scan_age=.12;context.native_age=.20;
  // Filtered scan/memory can omit this raw native return, while the independent
  // factory guard still checks it with its additional 1 cm measurement margin.
  context.native={{.40,.15}};
  EXPECT_FALSE(context.allows(.24,0.,0.));
  EXPECT_FALSE(context.allows(0.,0.,-.65));
  EXPECT_TRUE(context.allows(0.,0.,.65));
  EXPECT_TRUE(context.pivot_clear(.30));
  EXPECT_FALSE(context.pivot_clear(3.141592653589793));
  EXPECT_FALSE(context.pivot_clear(-3.141592653589793));
  context.native.clear();
  EXPECT_TRUE(context.allows(.24,0.,0.));
}

TEST(ExecutionAvoidance, FullPivotIncludesTheForwardGuardOutsideTheBodyRectangle)
{
  go2_navigation::ExecutionContext context;
  context.enabled=context.ready=true;context.half_length=.38;context.half_width=.175;
  context.near_guard_start=.14;context.near_guard_end=.43;context.near_guard_half_width=.205;
  // Radius exceeds the body's circumscribed circle, but the front guard will
  // reach it during a left turn. Both alignment and recovery must reject it.
  context.raw={{.30,.32}};context.points=context.raw;
  EXPECT_TRUE(go2_navigation::execution_arc_clear(context.points,0.,0.,1.57,.38,.175,1.));
  EXPECT_FALSE(context.pivot_clear(1.57));
  EXPECT_TRUE(context.pivot_clear(-.4));
}

TEST(ExecutionAvoidance, MemoryDisabledStillRequiresFreshScansAndKeepsImmediateCollisionChecks)
{
  const char * domain=std::getenv("ROS_DOMAIN_ID"),*local=std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || std::string(domain)!="90" || !local || std::string(local)!="1") {
    GTEST_SKIP()<<"Requires isolated localhost domain 90";
  }
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("memory_disabled_execution_test");
  for (const auto & prefix: {std::string("Live"),std::string("Remembered")}) {
    node->declare_parameter(prefix+".execution_safety.enabled",true);
    node->declare_parameter(prefix+".execution_safety.body_front",.38);
    node->declare_parameter(prefix+".execution_safety.body_rear",.38);
    node->declare_parameter(prefix+".execution_safety.body_half_width",.175);
  }
  node->declare_parameter("Live.execution_safety.memory_required",false);
  go2_navigation::ExecutionSafety live(node,"Live","base_link"), remembered(node,"Remembered","base_link");
  auto scan_pub=node->create_publisher<sensor_msgs::msg::LaserScan>("/scan_safety",rclcpp::SensorDataQoS());
  scan_pub->on_activate();
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  EXPECT_FALSE(live.snapshot("odom",0.,0.,0.).ready);
  auto publish=[&](bool occupied) {
    for (int i=0;i<30;++i) {
      sensor_msgs::msg::LaserScan scan;
      scan.header.frame_id="base_link";scan.header.stamp=node->now();
      scan.range_min=.05;scan.range_max=5.;scan.angle_min=-.30;scan.angle_increment=.01;
      scan.ranges.assign(61,std::numeric_limits<float>::infinity());
      if (occupied) {scan.ranges[30]=.40F;}
      scan_pub->publish(scan);executor.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  };
  publish(false);
  auto current=live.snapshot("odom",0.,0.,0.);
  ASSERT_TRUE(current.ready);EXPECT_TRUE(current.memory.empty());
  EXPECT_TRUE(current.allows(.24,0.,0.));
  EXPECT_FALSE(remembered.snapshot("odom",0.,0.,0.).ready);
  auto feedback = node->create_publisher<geometry_msgs::msg::TwistStamped>(
    "/safety/rejected_gait", rclcpp::QoS(1));
  feedback->on_activate();
  geometry_msgs::msg::TwistStamped blocked;
  blocked.header.frame_id = "base_link";
  blocked.header.stamp = node->now();
  blocked.twist.linear.x = .24;
  blocked.twist.angular.z = -.7;
  feedback->publish(blocked);
  publish(false);
  current = live.snapshot("odom",0.,0.,0.);
  EXPECT_FALSE(current.allows(.24, 0., -.7));
  EXPECT_TRUE(current.allows(.24, 0., .7));
  EXPECT_TRUE(current.allows(0., 0., -.7));
  EXPECT_TRUE(current.allows(0., 0., 0.));
  std::this_thread::sleep_for(std::chrono::milliseconds(410));
  publish(false);
  EXPECT_TRUE(live.snapshot("odom",0.,0.,0.).allows(.24,0.,-.7));
  publish(true);EXPECT_FALSE(live.snapshot("odom",0.,0.,0.).allows(.24,0.,0.));
  publish(false);EXPECT_TRUE(live.snapshot("odom",0.,0.,0.).allows(.24,0.,0.));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_FALSE(live.snapshot("odom",0.,0.,0.).ready);
  executor.remove_node(node->get_node_base_interface());
}

TEST(ExecutionAvoidance, NativeConstraintSnapshotRetainsEvidenceAgeAndClosesOnInvalidOrStaleData)
{
  const char * domain=std::getenv("ROS_DOMAIN_ID");
  const char * local=std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || std::string(domain)!="90" || !local || std::string(local)!="1") {
    GTEST_SKIP()<<"Requires isolated localhost domain 90";
  }
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("native_constraints_test");
  node->declare_parameter("FollowPath.execution_safety.enabled",true);
  node->declare_parameter("FollowPath.execution_safety.body_front",.38);
  node->declare_parameter("FollowPath.execution_safety.body_rear",.38);
  node->declare_parameter("FollowPath.execution_safety.body_half_width",.175);
  node->declare_parameter("FollowPath.execution_safety.unitree_constraints_required",true);
  go2_navigation::ExecutionSafety safety(node,"FollowPath","base_link");
  const auto qos=rclcpp::SensorDataQoS().keep_last(1);
  auto raw=node->create_publisher<sensor_msgs::msg::LaserScan>("/scan_safety",qos);
  auto memory=node->create_publisher<sensor_msgs::msg::PointCloud2>("/safety/remembered_obstacles",qos);
  auto native=node->create_publisher<sensor_msgs::msg::PointCloud2>("/safety/native_near_constraints",qos);
  raw->on_activate();memory->on_activate();native->on_activate();
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  auto publish=[&](std::string frame,bool occupied,double evidence,double lag=0.,int floor_mode=0) {
      for (int i=0;i<35;++i) {
        sensor_msgs::msg::LaserScan scan;
        scan.header.frame_id="base_link";scan.header.stamp=node->now();
        scan.range_min=.1;scan.range_max=5.;
        scan.angle_min=-M_PI;scan.angle_increment=M_PI/90.;
        scan.ranges.assign(181,std::numeric_limits<float>::infinity());
        scan.intensities.assign(181,std::numeric_limits<float>::quiet_NaN());
        if (floor_mode!=0) {
          for (std::size_t j=0;j<scan.ranges.size();++j) {
            const double a=scan.angle_min+j*scan.angle_increment;
            if (std::cos(a)<-std::cos(.75)) {scan.intensities[j]=-2.;}
          }
        }
        if (floor_mode==2) {scan.intensities.assign(181,2.);}
        if (floor_mode==3) {scan.intensities.resize(1);}
        raw->publish(scan);
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header.frame_id="odom";cloud.header.stamp=node->now();
        cloud.height=1;cloud.point_step=8;cloud.fields.resize(2);
        for (int j=0;j<2;++j) {
          cloud.fields[j].name=j==0?"x":"y";cloud.fields[j].offset=j*4;
          cloud.fields[j].datatype=7;cloud.fields[j].count=1;
        }
        memory->publish(cloud);
        cloud.header.frame_id=frame;
        cloud.header.stamp=node->now()-rclcpp::Duration::from_seconds(lag);
        cloud.point_step=12;cloud.width=occupied?1:0;cloud.row_step=cloud.width*12;
        cloud.fields.resize(3);cloud.fields[2].name="evidence_age";
        cloud.fields[2].offset=8;cloud.fields[2].datatype=7;cloud.fields[2].count=1;
        if (occupied) {
          const float data[3]={.40F,.18F,static_cast<float>(evidence)};
          cloud.data.resize(12);std::memcpy(cloud.data.data(),data,12);
        }
        native->publish(cloud);executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    };
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).ready);
  publish("odom",true,.08);
  auto context=safety.snapshot("odom",0.,0.,0.);
  ASSERT_TRUE(context.ready);ASSERT_EQ(context.native.size(),1U);
  EXPECT_GE(context.native_age,.18);
  EXPECT_FALSE(context.allows(.24,0.,0.));
  EXPECT_TRUE(context.allows(0.,0.,-.65));
  publish("odom",false,0.);
  EXPECT_TRUE(safety.snapshot("odom",0.,0.,0.).allows(.24,0.,0.));
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).allows(-.24,0.,0.));
  publish("odom",false,0.,0.,1);
  EXPECT_TRUE(safety.snapshot("odom",0.,0.,0.).allows(-.24,0.,0.));
  publish("odom",false,0.,0.,2);
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).allows(-.24,0.,0.));
  publish("odom",false,0.,0.,1);
  EXPECT_TRUE(safety.snapshot("odom",0.,0.,0.).allows(-.24,0.,0.));
  publish("odom",false,0.,0.,3);
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).allows(-.24,0.,0.));
  publish("unavailable",false,0.);
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).ready);
  publish("odom",true,.50);
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).ready);
  publish("odom",false,0.,.30);
  EXPECT_FALSE(safety.snapshot("odom",0.,0.,0.).ready);
  executor.remove_node(node->get_node_base_interface());
}

TEST(ExecutionAvoidance, AvoidsEnteringTheRawInterlockWhileAllowingAnAwayArc)
{
  go2_navigation::ExecutionContext context;
  context.enabled = context.ready = true;
  context.half_length = .38;
  context.half_width = .15;
  context.scan_age = .15;
  context.raw = context.points = {{.53, .17}};
  ASSERT_TRUE(context.allows(.24, 0., 0.));  // Misses the body rectangle.
  context.near_guard_start = .14;
  context.near_guard_end = .43;
  context.near_guard_half_width = .18;
  EXPECT_FALSE(context.allows(.24, 0., 0.));
  EXPECT_TRUE(context.allows(.24, 0., -.60));

  // A projected return already in the region may be outside the raw guard's
  // height band. It must not disqualify a safe turn away from the obstacle.
  context.raw = context.points = {{.42, .17}};
  EXPECT_TRUE(context.allows(0., 0., -.60));
}

TEST(ExecutionAvoidance, RemovesOnlyPointsOutsideEveryAllowedCommandSweep)
{
  go2_navigation::ExecutionContext context;
  context.enabled = context.ready = true;
  context.half_length = .38;
  context.half_width = .175;
  context.scan_age = .30;
  context.near_guard_start = .14;
  context.near_guard_end = .43;
  context.near_guard_half_width = .205;
  context.raw = {{.92, .0}, {3., 0.}};
  context.memory = {{-.36, .20}, {-2.5, 0.}};
  context.points = {{.92, 0.}, {-.36, .20}, {3., 0.}, {-2.5, 0.}};
  auto nearby = context;
  nearby.discard_points_outside_command_horizon(.65, 1.4);
  ASSERT_EQ(nearby.points.size(), 2u);
  ASSERT_EQ(nearby.raw.size(), 1u);
  ASSERT_EQ(nearby.memory.size(), 1u);
  for (double speed : {0., .22, .45, .65}) {
    for (double yaw : {-1.4, -.60, 0., .60, 1.4}) {
      EXPECT_EQ(nearby.allows(speed, 0., yaw), context.allows(speed, 0., yaw));
    }
  }
}
