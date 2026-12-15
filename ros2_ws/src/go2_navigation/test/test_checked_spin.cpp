#include <cstring>
#include <thread>
#include "gtest/gtest.h"
#include "nav2_util/lifecycle_node.hpp"
#include "../src/checked_spin.cpp"

TEST(CheckedRecovery, RejectsBlockedSweepBeforeMotionAndRechecksNewMemory)
{
  const char * domain=std::getenv("ROS_DOMAIN_ID");
  const char * local=std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || std::string(domain)!="90" || !local || std::string(local)!="1") {
    GTEST_SKIP()<<"Requires isolated localhost domain 90";
  }
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("checked_recovery_test");
  node->declare_parameter("cycle_frequency",10.);
  node->declare_parameter("global_frame",std::string("map"));
  node->declare_parameter("robot_base_frame",std::string("base_link"));
  node->declare_parameter("transform_tolerance",.2);
  node->declare_parameter("spin.execution_safety.enabled",true);
  node->declare_parameter("spin.execution_safety.body_front",.38);
  node->declare_parameter("spin.execution_safety.body_rear",.38);
  node->declare_parameter("spin.execution_safety.body_half_width",.175);
  auto tf=std::make_shared<tf2_ros::Buffer>(node->get_clock());
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id="map";transform.child_frame_id="base_link";
  transform.transform.rotation.w=1.;transform.header.stamp=node->now();
  tf->setTransform(transform,"test",true);
  go2_navigation::CheckedSpin spin;
  spin.configure(node,"spin",tf,nullptr);spin.activate();
  auto sensor=std::make_shared<rclcpp::Node>("recovery_observations");
  auto scans=sensor->create_publisher<sensor_msgs::msg::LaserScan>("/scan_safety",rclcpp::SensorDataQoS());
  auto memory=sensor->create_publisher<sensor_msgs::msg::PointCloud2>("/safety/remembered_obstacles",rclcpp::SensorDataQoS());
  int moving=0;
  auto commands=sensor->create_subscription<geometry_msgs::msg::Twist>("/cmd_vel",10,
    [&](const geometry_msgs::msg::Twist & cmd){if (std::abs(cmd.angular.z)>1.e-6) {++moving;}});
  auto goal=std::make_shared<nav2_behaviors::SpinAction::Goal>();
  goal->target_yaw=3.14159265;goal->time_allowance.sec=12;
  EXPECT_EQ(spin.onRun(goal),nav2_behaviors::Status::FAILED); // No observations.
  const auto observe=[&](bool occupied,double scan_lag=0.) {
      sensor_msgs::msg::LaserScan scan;
      scan.header.frame_id="base_link";scan.angle_min=-3.14;scan.angle_increment=.01;
      scan.range_min=.05;scan.range_max=5.5;scan.ranges.assign(629,INFINITY);
      sensor_msgs::msg::PointCloud2 cloud;cloud.header.frame_id="map";
      cloud.height=1;cloud.width=occupied?1:0;cloud.point_step=8;cloud.row_step=cloud.width*8;
      for (int i=0;i<2;++i) {sensor_msgs::msg::PointField f;f.name=i?"y":"x";
        f.offset=4*i;f.datatype=7;f.count=1;cloud.fields.push_back(f);}
      cloud.data.resize(cloud.row_step);
      if (occupied) {const float xy[]={-.058f,.176f};std::memcpy(cloud.data.data(),xy,8);}
      for (int i=0;i<15;++i) {
        cloud.header.stamp=node->now();
        scan.header.stamp=node->now()-rclcpp::Duration::from_seconds(scan_lag);
        scans->publish(scan);memory->publish(cloud);
        rclcpp::spin_some(node->get_node_base_interface());rclcpp::spin_some(sensor);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    };
  observe(false,.30);
  EXPECT_EQ(spin.onRun(goal),nav2_behaviors::Status::FAILED); // Final gate's age limit.
  observe(true);
  EXPECT_EQ(spin.onRun(goal),nav2_behaviors::Status::FAILED);
  goal->target_yaw=-3.14159265;
  EXPECT_EQ(spin.onRun(goal),nav2_behaviors::Status::FAILED);
  observe(false);
  EXPECT_EQ(spin.onRun(goal),nav2_behaviors::Status::SUCCEEDED);
  observe(true);
  EXPECT_EQ(spin.onCycleUpdate(),nav2_behaviors::Status::FAILED);
  rclcpp::spin_some(sensor);EXPECT_EQ(moving,0);
  spin.deactivate();spin.cleanup();
}
