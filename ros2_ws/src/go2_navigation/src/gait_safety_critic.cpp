// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <sstream>
#include "dwb_core/trajectory_critic.hpp"
#include "dwb_core/exceptions.hpp"
#include "go2_navigation/costmap_geometry.hpp"
#include "go2_navigation/crossing_preference.hpp"
#include "go2_navigation/execution_safety.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "std_msgs/msg/string.hpp"

namespace go2_navigation
{
class GaitSafetyCritic : public dwb_core::TrajectoryCritic
{
public:
  void onInit() override
  {
    auto node = node_.lock();
    auto parameter = [&](const std::string & key, double value) {
        const auto name = dwb_plugin_name_ + "." + name_ + "." + key;
        nav2_util::declare_parameter_if_not_declared(node, name, rclcpp::ParameterValue(value));
        return node->get_parameter(name).as_double();
      };
    minimum_ = parameter("minimum_translation", 0.22);
    history_timeout_ = parameter("history_timeout", 0.5);
    turn_commitment_seconds_ = parameter("turn_commitment_seconds", 2.0);
    preferred_cruise_ = parameter("preferred_cruise_speed", 0.65);
    cruise_weight_ = parameter("cruise_weight", 2.0);
    if (!std::isfinite(minimum_) || minimum_ <= 0.0 ||
      !std::isfinite(history_timeout_) || history_timeout_ <= 0.0 ||
      !std::isfinite(turn_commitment_seconds_) || turn_commitment_seconds_ < 0.0 ||
      !std::isfinite(preferred_cruise_) || preferred_cruise_ <= 0. ||
      !std::isfinite(cruise_weight_) || cruise_weight_ < 0.)
    {throw std::runtime_error("Invalid gait safety critic parameters");}
    clock_ = node->get_clock();
    execution_safety_ = std::make_unique<ExecutionSafety>(
      node, dwb_plugin_name_, costmap_ros_->getBaseFrameID());
    if (execution_safety_->enabled()) {
      crossing_sub_ = node->create_subscription<CrossingPreference::Cloud>(
        "/navigation/crossing_motion", rclcpp::SensorDataQoS().keep_last(1),
        [this](CrossingPreference::Cloud::ConstSharedPtr message) {
          std::atomic_store(&latest_crossing_, std::move(message));
        });
    }
    diagnostics_ = rclcpp::create_publisher<std_msgs::msg::String>(
      node, "/navigation/trajectory_diagnostics", rclcpp::QoS(1).best_effort());
  }

  // DWB resets critics on every global replan. Command continuity belongs to
  // a navigation goal, not the latest 2 Hz copy of its path.
  void reset() override {}

  bool prepare(
    const geometry_msgs::msg::Pose2D & pose, const nav_2d_msgs::msg::Twist2D & velocity,
    const geometry_msgs::msg::Pose2D & goal, const nav_2d_msgs::msg::Path2D &) override
  {
    const double now = clock_->now().seconds();
    if (!have_goal_ || std::hypot(goal.x - goal_.x, goal.y - goal_.y) > 0.15 ||
      now < previous_time_ || now - previous_time_ > history_timeout_)
    {have_previous_ = false; turn_commitment_.reset(); turn_progress_.reset();}
    evaluation_time_ = now;
    evaluation_yaw_ = pose.theta;
    turn_progress_.observe(pose.theta,now);
    if (turn_progress_.progressed()) {
      turn_commitment_.observed_progress(now,turn_commitment_seconds_);
    }
    goal_ = goal; have_goal_ = true;
    cruise_active_ = std::hypot(goal.x-pose.x, goal.y-pose.y) > 1.0;
    execution_ = execution_safety_->snapshot(
      costmap_ros_->getGlobalFrameID(), pose.x, pose.y, pose.theta);
    const auto footprint = execution_.enabled ?
      std::make_pair(execution_.half_length, execution_.half_width) :
      footprint_half_extents(costmap_ros_->getRobotFootprint());
    const auto costmap_points = execution_.enabled ? std::vector<ObstaclePoint>{} :
      local_obstacles(*costmap_ros_->getCostmap(), pose.x, pose.y,
      pose.theta, costmap_ros_->getLayeredCostmap()->isTrackingUnknown());
    const auto & points = execution_.enabled ? execution_.points : costmap_points;
    const double measured_speed=std::hypot(velocity.x,velocity.y);
    limits_=walking_caution_.update(anticipated_clearance_limits(
      points,footprint.first,footprint.second,velocity.x,velocity.y,velocity.theta),
      now,measured_speed,velocity.theta,!execution_.enabled || execution_.ready);
    turn_limits_=turn_caution_.update(clearance_limits(points,footprint.first,footprint.second,true),
      now,measured_speed,velocity.theta,!execution_.enabled || execution_.ready);
    const bool walking = execution_.ready && cruise_active_ && velocity.x >= minimum_;
    crossing_.prepare(walking ? std::atomic_load(&latest_crossing_) : nullptr,
      costmap_ros_->getGlobalFrameID(), now, pose, std::min(preferred_cruise_,limits_.linear),
      footprint.first, footprint.second, std::atan2(goal.y-pose.y, goal.x-pose.x));
    // Every accepted sample is bounded by these speed limits. Cull points
    // outside the longest possible contact horizon once for all the samples.
    execution_.discard_points_outside_command_horizon(
      limits_.linear + 1.e-5, std::max(limits_.angular, turn_limits_.angular) + 1.e-5);
    // Only commit while the previous same-side gait remains executable NOW.
    // Do not forbid an escape because the old side became occupied/stale.
    committed_turn_clear_ = have_previous_ && execution_.enabled && !turn_progress_.stalled() &&
      std::hypot(previous_.x, previous_.y) < 1.e-5 &&
      std::abs(previous_.theta) <= turn_limits_.angular + 1.e-5 &&
      execution_.allows(0., 0., previous_.theta);
    crossing_options_ = 0;
    rejected_ = rejected_execution_ = rejected_turn_ = candidates_ = 0;
    return true;
  }

  double scoreTrajectory(const dwb_msgs::msg::Trajectory2D & trajectory) override
  {
    ++candidates_;
    const auto & v = trajectory.velocity;
    const double speed = std::hypot(v.x, v.y);
    const auto & limits = speed < 1.e-5 ? turn_limits_ : limits_;
    if (!std::isfinite(speed) || !std::isfinite(v.theta) ||
      (speed > 1.e-5 && speed + 1.e-5 < minimum_) ||
      speed > limits.linear + 1.e-5 || std::abs(v.theta) > limits.angular + 1.e-5)
    {
      ++rejected_;
      throw dwb_core::IllegalTrajectoryException(name_, "Outside gait/clearance velocity envelope");
    }
    double gait_cost = 0.;
    if (!execution_.allows(v.x, v.y, v.theta, cruise_active_ ? &gait_cost : nullptr)) {
      ++rejected_execution_;
      throw dwb_core::IllegalTrajectoryException(
              name_, "Physical arc would be stopped or reduced below gait by the final safety gate");
    }
    if (!turn_commitment_.permits(
        v.x, v.y, v.theta, evaluation_time_, committed_turn_clear_))
    {
      ++rejected_turn_;
      throw dwb_core::IllegalTrajectoryException(
              name_, "Opposite pure turn deferred while committed direction remains collision-free");
    }
    if (!turn_progress_.permits(v.x,v.y,v.theta)) {
      ++rejected_turn_;
      throw dwb_core::IllegalTrajectoryException(name_,"Pure turn has no measured yaw progress");
    }
    const double continuity = have_previous_ ? continuity_cost(v.x, v.y, v.theta,
      previous_.x, previous_.y, previous_.theta) : 0.0;
    const double crossing_cost = crossing_.cost(trajectory);
    if (crossing_.active() && crossing_cost < CrossingPreference::neutral) {++crossing_options_;}
    return continuity + crossing_cost + gait_cost + (cruise_active_ ? cruise_weight_ *
      cruise_speed_cost(speed, limits_.linear, preferred_cruise_) : 0.0);
  }

  void debrief(const nav_2d_msgs::msg::Twist2D & command) override
  {
    previous_ = command; previous_time_ = clock_->now().seconds(); have_previous_ = true;
    turn_commitment_.record(command.x, command.y, command.theta,
      previous_time_, turn_commitment_seconds_);
    turn_progress_.record(command.x,command.y,command.theta,evaluation_yaw_,previous_time_);
    if (crossing_.active() != last_crossing_ || previous_time_ - last_diagnostic_ >= 0.5) {
      last_crossing_ = crossing_.active();
      last_diagnostic_ = previous_time_;
      std::ostringstream out;
      out << "{\"linear_limit\":" << limits_.linear << ",\"angular_limit\":" << limits_.angular
          << ",\"candidates\":" << candidates_ << ",\"rejected_velocity\":" << rejected_
          << ",\"rejected_execution\":" << rejected_execution_
          << ",\"rejected_turn_reversal\":" << rejected_turn_
          << ",\"turn_direction\":" << turn_commitment_.direction()
          << ",\"turn_stalled\":" << (turn_progress_.stalled() ? "true" : "false")
          << ",\"execution_ready\":" << (execution_.ready ? "true" : "false")
          << ",\"crossing_active\":" << (crossing_.active() ? "true" : "false")
          << ",\"crossing_options\":" << crossing_options_
          << ",\"command\":[" << command.x << ',' << command.theta << "]}";
      std_msgs::msg::String message; message.data = out.str(); diagnostics_->publish(message);
    }
  }

private:
  CrossingPreference crossing_;
  bool last_crossing_{false};
  unsigned int crossing_options_{0};
  CrossingPreference::Cloud::ConstSharedPtr latest_crossing_;
  rclcpp::Subscription<CrossingPreference::Cloud>::SharedPtr crossing_sub_;
  MotionLimits limits_, turn_limits_;
  SmoothCautionLimits walking_caution_,turn_caution_;
  double preferred_cruise_{.65}, cruise_weight_{2.0};
  bool cruise_active_{false};
  std::unique_ptr<ExecutionSafety> execution_safety_;
  ExecutionContext execution_;
  geometry_msgs::msg::Pose2D goal_;
  nav_2d_msgs::msg::Twist2D previous_;
  bool have_goal_{false}, have_previous_{false};
  double minimum_{0.22}, history_timeout_{0.5}, previous_time_{0.0}, last_diagnostic_{-1.e30};
  double turn_commitment_seconds_{2.0}, evaluation_time_{0.0};
  bool committed_turn_clear_{false};
  PureTurnCommitment turn_commitment_;
  PureTurnProgress turn_progress_;
  double evaluation_yaw_{0.};
  unsigned int candidates_{0}, rejected_{0}, rejected_execution_{0}, rejected_turn_{0};
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diagnostics_;
};
}  // namespace go2_navigation
PLUGINLIB_EXPORT_CLASS(go2_navigation::GaitSafetyCritic, dwb_core::TrajectoryCritic)
