// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include "go2_navigation/rotation_helpers.hpp"
#include "go2_navigation/costmap_geometry.hpp"
#include "go2_navigation/execution_safety.hpp"
#include "go2_navigation/turn_recovery_search.hpp"
#include <deque>
#include "nav2_rotation_shim_controller/nav2_rotation_shim_controller.hpp"
#include "std_msgs/msg/string.hpp"

namespace go2_navigation
{

class RotationBlocked : public nav2_core::PlannerException
{
public:
  RotationBlocked() : nav2_core::PlannerException("Stable rotation footprint is obstructed") {}
};

class StableRotationShim : public nav2_rotation_shim_controller::RotationShimController
{
public:
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override
  {
    RotationShimController::configure(parent, name, std::move(tf), std::move(costmap));
    auto node = parent.lock();
    execution_safety_ = std::make_unique<ExecutionSafety>(
      node, name, costmap_ros_->getBaseFrameID());
    auto parameter = [&](const std::string & key, double value) {
        nav2_util::declare_parameter_if_not_declared(
          node, name + "." + key, rclcpp::ParameterValue(value));
        return node->get_parameter(name + "." + key).as_double();
      };
    min_rotation_speed_ = parameter("min_rotation_angular_vel", 0.55);
    final_rotation_speed_ = parameter("final_rotation_angular_vel", 0.60);
    rotation_gain_ = parameter("rotation_gain", 1.8);
    max_transform_age_ = parameter("max_transform_age", 0.8);
    min_final_rotation_speed_ = parameter("final_min_rotation_angular_vel", 0.50);
    goal_hysteresis_ = parameter("goal_position_hysteresis", 0.12);
    goal_identity_ = parameter("goal_identity_distance", 0.15);
    approach_distance_ = parameter("goal_approach_distance", 0.90);
    approach_speed_ = parameter("goal_approach_speed", 0.24);
    passing_speed_ = parameter("passing_speed", 0.55);
    position_approach_distance_ = parameter("position_approach_distance", 0.30);
    corridor_max_width_ = parameter("corridor_max_width", 1.20);
    corridor_margin_ = parameter("corridor_margin", 0.02);
    walking_heading_limit_ = parameter("walking_heading_limit", 0.95);
    nav2_util::declare_parameter_if_not_declared(
      node, name + ".corridor_alignment", rclcpp::ParameterValue(true));
    corridor_enabled_ = node->get_parameter(name + ".corridor_alignment").as_bool();
    tracking_path_ = rclcpp::create_publisher<nav_msgs::msg::Path>(
      node, "/navigation/tracking_path", rclcpp::QoS(1));
    diagnostics_ = rclcpp::create_publisher<std_msgs::msg::String>(
      node, "/navigation/controller_diagnostics", rclcpp::QoS(1).best_effort());
    if (min_rotation_speed_ < 0.0 || final_rotation_speed_ <= 0.0 ||
      rotation_gain_ <= 0.0 || max_transform_age_ <= 0.0 ||
      rotate_to_heading_angular_vel_ <= 0.0 || max_angular_accel_ <= 0.0 ||
      min_final_rotation_speed_ <= 0.0 || goal_hysteresis_ < 0.0 || goal_identity_ <= 0.0 ||
      approach_distance_ <= 0.0 || approach_speed_ <= 0.0 || position_approach_distance_ <= 0.0 ||
      !std::isfinite(passing_speed_) || passing_speed_ < .22 || passing_speed_ > .80 ||
      !std::isfinite(corridor_max_width_) || corridor_max_width_ <= 0.0 ||
      !std::isfinite(corridor_margin_) || corridor_margin_ < 0.0 ||
      !std::isfinite(walking_heading_limit_) || walking_heading_limit_ <= 0. ||
      walking_heading_limit_ > 1.4)
    {
      throw std::runtime_error("Invalid stable rotation controller limits");
    }
    RCLCPP_INFO(
      logger_, "Stable rotation: checked turn selection and measured yaw progress, %.2f rad/s path turn",
      rotate_to_heading_angular_vel_);
  }

  void setPlan(const nav_msgs::msg::Path & path) override
  {
    RotationShimController::setPlan(path);
    std::lock_guard<std::mutex> lock(mutex_);
    const bool same_goal = have_goal_ && !path.poses.empty() &&
      same_navigation_goal(last_goal_, path.poses.back(), goal_identity_);
    if (!same_goal) {
      direction_.reset();
      goal_direction_.reset();
      path_turn_.reset();
      in_rotation_ = false;
      last_angular_vel_ = 0.0;
      goal_capture_.reset();
      terminal_turn_ = false;
      handoff_.reset();
      turn_reposition_.reset();
      recovery_sequence_.clear();recovery_search_attempts_=0;recovery_search_time_=-1.e30;
      recovery_sequence_failed_=false;
      corridor_misses_ = 0;
      corridor_ = {};
      last_walking_speed_ = 0.;
    }
    last_path_publish_ = -1.e30;
    have_goal_ = !path.poses.empty();
    if (have_goal_) {last_goal_ = path.poses.back();}
  }

  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity,
    nav2_core::GoalChecker * goal_checker) override
  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> costmap_lock(
      *costmap_ros_->getCostmap()->getMutex());
    std::unique_lock<std::mutex> state_lock(mutex_);
    if (current_path_.poses.empty() || goal_checker == nullptr) {
      throw nav2_core::PlannerException("Stable rotation needs a path and goal checker");
    }
    const auto current_time = clock_->now();
    const rclcpp::Time pose_stamp(pose.header.stamp, current_time.get_clock_type());
    if (pose_stamp.nanoseconds() == 0 ||
      (current_time - pose_stamp).seconds() > max_transform_age_)
    {
      throw nav2_core::PlannerException("Robot pose is stale during path alignment");
    }
    auto goal = current_path_.poses.back();
    goal.header.frame_id = current_path_.header.frame_id;
    goal = latest_path_pose(*tf_, goal, pose.header.frame_id, current_time, max_transform_age_);
    geometry_msgs::msg::Pose pose_tolerance;
    geometry_msgs::msg::Twist velocity_tolerance;
    if (!goal_checker->getTolerances(pose_tolerance, velocity_tolerance)) {
      throw nav2_core::PlannerException("Goal checker did not provide tolerances");
    }
    const double goal_distance = std::hypot(
      pose.pose.position.x - goal.pose.position.x, pose.pose.position.y - goal.pose.position.y);
    if (!rotate_to_goal_heading_ && goal_distance <= pose_tolerance.position.x) {
      geometry_msgs::msg::TwistStamped stopped;
      stopped.header = pose.header;
      last_angular_vel_ = 0.0;
      recovery_sequence_.clear();
      if (turn_reposition_) {turn_reposition_->finished=true;}
      publish_diagnostic("goal_stop", stopped, 0.0);
      return stopped;
    }
    const double yaw = tf2::getYaw(pose.pose.orientation);
    execution_ = execution_safety_->snapshot(costmap_ros_->getGlobalFrameID(),
      pose.pose.position.x, pose.pose.position.y, yaw);
    if (execution_.enabled && !execution_.ready) {
      throw nav2_core::PlannerException("Execution safety observations are unavailable or stale");
    }
    const auto footprint = execution_.enabled ?
      std::make_pair(execution_.half_length, execution_.half_width) :
      footprint_half_extents(costmap_ros_->getRobotFootprint());
    obstacles_ = execution_.enabled ? execution_.points :
      local_obstacles(*costmap_ros_->getCostmap(), pose.pose.position.x,
      pose.pose.position.y, yaw, costmap_ros_->getLayeredCostmap()->isTrackingUnknown());
    if (execution_.enabled && !execution_arc_clear(
        obstacles_, 0., 0., 0., footprint.first, footprint.second, 0.))
    {
      geometry_msgs::msg::TwistStamped stopped;
      stopped.header = pose.header;
      last_angular_vel_ = 0.;
      publish_diagnostic("body_obstructed", stopped, 0.);
      const auto inside=[&](const ObstaclePoint & p) {
          return std::abs(p.x)<=footprint.first && std::abs(p.y)<=footprint.second;
        };
      RCLCPP_WARN_THROTTLE(logger_,*clock_,2000,
        "Holding for protected-body overlap: scan=%zu memory=%zu native=%zu; scan age %.3f s",
        static_cast<std::size_t>(std::count_if(execution_.raw.begin(),execution_.raw.end(),inside)),
        static_cast<std::size_t>(std::count_if(execution_.memory.begin(),execution_.memory.end(),inside)),
        static_cast<std::size_t>(std::count_if(execution_.native.begin(),execution_.native.end(),inside)),
        execution_.scan_age);
      // An expected obstacle hold is a valid zero command. Throwing at 20 Hz
      // exhausted controller patience, canceled the path and restarted the BT
      // every 1.2 s. The normal measured-progress deadline still bounds waits.
      return stopped;
    }
    if (turn_reposition_ && std::hypot(
        pose.pose.position.x - turn_reposition_->x, pose.pose.position.y - turn_reposition_->y) >
        std::max(.50,turn_reposition_->distance+.20))
    {
      turn_reposition_.reset();
    }
    const double measured_speed=std::hypot(velocity.linear.x,velocity.linear.y);
    measured_speed_=measured_speed;
    // A bounded budget belongs to one local trap, not the whole mission.
    if (recovery_sequence_.empty() && recovery_search_attempts_>0 &&
      std::hypot(pose.pose.position.x-recovery_origin_x_,pose.pose.position.y-recovery_origin_y_)>1.0) {
      recovery_search_attempts_=0;recovery_sequence_failed_=false;
    }
    turn_speed_limit_=turn_caution_.update(
      clearance_limits(obstacles_,footprint.first,footprint.second,true),
      current_time.seconds(),measured_speed,velocity.angular.z).angular;
    // Faster path alignment must not speed up terminal position corrections.
    if (goal_distance <= position_approach_distance_) {
      turn_speed_limit_ = std::min(turn_speed_limit_, 1.40);
    }
    const auto limits=walking_caution_.update(anticipated_clearance_limits(
      obstacles_,footprint.first,footprint.second,velocity.linear.x,velocity.linear.y,
      velocity.angular.z),current_time.seconds(),measured_speed,velocity.angular.z);
    if (!recovery_sequence_.empty()) {
      if (auto command=run_recovery_sequence(pose,current_time.seconds())) {
        publish_diagnostic("turn_sequence",*command,0.);return *command;
      }
    }
    // A newly visible straight segment must not interrupt an active
    // reposition. Re-evaluate the remaining walk against fresh observations.
    if (turn_reposition_ && !turn_reposition_->finished &&
      goal_distance > position_approach_distance_ + .15)
    {
      if (auto command = reposition_for_turn(pose, velocity.angular.z, current_time.seconds(), 0.)) {
        last_angular_vel_ = command->twist.angular.z;
        publish_diagnostic(command->twist.linear.x < 0. ? "turn_retreat" : "turn_reposition",
          *command, 0.);
        return *command;
      }
    }
    const double near_lookahead = std::min(forward_sampling_distance_, 0.45);
    const double open_fraction = execution_.enabled ?
      std::clamp((limits.linear - 0.50) / 0.15, 0.0, 1.0) : 1.0;
    const double lookahead = near_lookahead + open_fraction *
      (forward_sampling_distance_ - near_lookahead);
    auto sampled = sampled_path(pose, current_time, lookahead);
    const auto & sample = sampled.second;
    const double bearing = std::atan2(sample.pose.position.y - pose.pose.position.y,
      sample.pose.position.x - pose.pose.position.x);
    const double tangent = std::atan2(sample.pose.position.y - sampled.first.pose.position.y,
      sample.pose.position.x - sampled.first.pose.position.x);
    // Use current wall observations for steering. Historical obstacles are
    // still checked by the execution envelope and the local costmap.
    const auto detected = corridor_enabled_ ? detect_path_corridor(
      execution_.enabled ? execution_.raw : obstacles_,
      angles::shortest_angular_distance(yaw, tangent), corridor_max_width_) : Corridor{};
    if (detected.detected) {
      corridor_ = detected; corridor_misses_ = 0;
    } else if (++corridor_misses_ >= 3) {corridor_ = {};}
    // Short hysteresis changes only alignment preference. Every command is
    // still checked against the current costmap and the independent scan gate.
    const bool narrow = corridor_.detected;
    if (detected.detected && detected.width() < 2.0 * std::min(footprint.first, footprint.second)) {
      std::vector<ObstaclePoint> local_path;
      const double c = std::cos(yaw), s = std::sin(yaw);
      for (auto point : current_path_.poses) {
        point.header.frame_id = current_path_.header.frame_id;
        point = latest_path_pose(*tf_, point, pose.header.frame_id, current_time, max_transform_age_);
        const double dx = point.pose.position.x - pose.pose.position.x;
        const double dy = point.pose.position.y - pose.pose.position.y;
        local_path.push_back({c * dx + s * dy, -s * dx + c * dy});
      }
      if (path_enters_corridor(detected, local_path)) {
        geometry_msgs::msg::TwistStamped stopped; stopped.header = pose.header;
        publish_diagnostic("corridor_blocked", stopped, 0.0);
        throw nav2_core::PlannerException("Observed corridor is narrower than the protected body on this path");
      }
    }
    const double heading = detected.detected ? yaw + detected.heading : narrow ? tangent : bearing;
    const double narrow_tolerance = narrow ? corridor_heading_tolerance(
      corridor_, footprint.first, footprint.second, corridor_margin_) : 0.0;
    const double disengage = narrow && narrow_tolerance > 0.0 ?
      std::min(angular_disengage_threshold_, 0.5 * narrow_tolerance) : angular_disengage_threshold_;
    const double engage = narrow && narrow_tolerance > 0.0 ?
      std::min(angular_dist_threshold_, 0.8 * narrow_tolerance) : angular_dist_threshold_;
    const double sample_x = sample.pose.position.x - pose.pose.position.x;
    const double sample_y = sample.pose.position.y - pose.pose.position.y;
    const double c = std::cos(yaw), s = std::sin(yaw);
    if (execution_.enabled && detected.detected && detected.width() <= .70 &&
      detected.width() >= 2.0 * execution_.half_width &&
      std::abs(detected.heading) <= .25 && goal_distance > position_approach_distance_ &&
      path_enters_corridor(detected, {{c * sample_x + s * sample_y, -s * sample_x + c * sample_y}}))
    {
      // Centre between the measured walls. Choose the fastest checked gait
      // allowed by this clearance instead of fixing every passage at .24 m/s.
      const double cruise = std::min(limits.linear, passing_speed_);
      const double ramp = short_arc_preference(cruise, 0., last_walking_speed_, 0.,
        current_time.seconds() - last_walking_time_, execution_.minimum_translation).linear;
      double previous_speed = -1.;
      for (const double speed : {ramp, passing_speed_, .40, .32, .26, .24}) {
        const double vx = std::min({speed, limits.linear, passing_speed_});
        if (vx == previous_speed) {continue;}
        previous_speed = vx;
        if (vx < execution_.minimum_translation) {continue;}
        const double desired = corridor_center_yaw(detected, vx, forward_sampling_distance_);
        const double age = current_time.seconds() - last_walking_time_;
        const double previous = age >= 0. && age <= .30 && last_walking_speed_ >= .10 ?
          last_angular_vel_ : velocity.angular.z;
        const double step = std::min(.8, max_angular_accel_) * control_duration_;
        const double smooth = std::clamp(desired, previous-step, previous+step);
        // Try a continuous steering command first. If it cannot fit, try the
        // desired/gentler/straight arcs before falling back to a stationary
        // alignment. Every candidate uses today's full collision constraints.
        double previous_yaw = std::numeric_limits<double>::infinity();
        for (const double wz : {smooth, desired, desired * .5, 0.}) {
          if (std::abs(wz) > limits.angular || std::abs(wz - previous_yaw) < 1.e-6) {continue;}
          previous_yaw = wz;
          const double horizon = std::min(simulate_ahead_time_, goal_distance / vx);
          if (!execution_.allows(vx, 0., wz) ||
            !execution_arc_clear(obstacles_, vx, 0., wz, footprint.first, footprint.second, horizon) ||
            !walking_arc_clear(pose, vx, wz, horizon))
          {
            continue;
          }
          geometry_msgs::msg::TwistStamped command;
          command.header = pose.header;
          command.twist.linear.x = vx;
          command.twist.angular.z = wz;
          in_rotation_ = false;
          path_turn_.reset();
          path_updated_ = false;
          last_angular_vel_ = wz;
          publish_diagnostic("corridor_center", command, narrow_tolerance);
          return command;
        }
      }
    }
    if (!rotate_to_goal_heading_ && goal_distance < position_approach_distance_ &&
      std::hypot(sample.pose.position.x - goal.pose.position.x,
      sample.pose.position.y - goal.pose.position.y) <= pose_tolerance.position.x)
    {
      if (auto command = approach_position(
          pose, goal, goal_distance, pose_tolerance.position.x, velocity.linear.x))
      {
        last_angular_vel_ = command->twist.angular.z;
        publish_diagnostic("goal_approach", *command, narrow_tolerance);
        return *command;
      }
      // If the direct final arc is obstructed, retain full DWB obstacle detours.
    } else {
      terminal_turn_ = false;
    }
    if (rotate_to_goal_heading_ && goal_capture_.update(
        goal_distance, pose_tolerance.position.x, goal_hysteresis_))
    {
      const double yaw_tolerance = std::abs(tf2::getYaw(pose_tolerance.orientation));
      const double error = goal_direction_.error(angles::shortest_angular_distance(
          tf2::getYaw(pose.pose.orientation), tf2::getYaw(goal.pose.orientation)));
      return rotate(error, yaw_tolerance, final_rotation_speed_, pose, min_final_rotation_speed_);
    }

    const double shortest_error = angles::shortest_angular_distance(yaw, heading);
    const double now = current_time.seconds();
    path_turn_.update(heading, yaw, now);
    if (execution_.enabled && !narrow && !path_turn_.escape() &&
      std::abs(shortest_error) <= std::max(disengage, std::min(.55, walking_heading_limit_)) &&
      goal_distance > approach_distance_)
    {
      const double sample_distance = std::hypot(sample_x, sample_y);
      // A small release band avoids switching controllers every time a
      // grazing side return nudges the clearance cap across 0.50 m/s.
      const bool continuing_detour = last_mode_ == "detour_entry" &&
        now >= last_walking_time_ && now - last_walking_time_ <= .15 &&
        last_walking_speed_ >= execution_.minimum_translation;
      if (limits.linear <= (continuing_detour ? .52 : .50) && sample_distance >= .15) {
        // A stopped robot beside an obstacle can keep scoring in-place turns
        // even with an ordinary detour heading. Try a checked walking arc
        // before demanding near-perfect alignment and a stationary pivot.
        double previous_speed = -1.;
        for (const double speed : {passing_speed_, .40, .32, .26, .24}) {
          const double vx = std::min({speed, limits.linear, passing_speed_});
          if (vx == previous_speed) {continue;}
          previous_speed = vx;
          const double wz = std::clamp(2.0 * vx * std::sin(shortest_error) / sample_distance,
              -limits.angular, limits.angular);
          const MotionLimits desired{vx, wz};
          const auto ramp = short_arc_preference(vx, wz, last_walking_speed_,
            last_angular_vel_, now - last_walking_time_, execution_.minimum_translation);
          // A post just beyond the current braking arc can stop the next
          // command. Try slightly more steering on the path side at the
          // same speed first. Limit the extra bend to 6 cm at the sample.
          const double extra = std::min(.24, .12 * vx / (sample_distance * sample_distance));
          const auto bend = [&](double delta) {
              return MotionLimits{vx, std::copysign(
                std::min(limits.angular, std::abs(wz) + delta), wz)};
            };
          const bool steering = std::abs(shortest_error) > .05;
          const auto gentle = steering ? bend(extra * .5) : desired;
          const auto wider = steering ? bend(extra) : desired;
          std::optional<MotionLimits> chosen;
          MotionLimits previous{-1., 0.};
          for (const auto & arc : {ramp, desired, gentle, wider}) {
            if (arc.linear < execution_.minimum_translation ||
              (arc.linear == previous.linear && arc.angular == previous.angular)) {continue;}
            previous = arc;
            const double horizon = std::min(simulate_ahead_time_, sample_distance / arc.linear);
            double cost = 0.;
            if (!execution_.allows(arc.linear, 0., arc.angular, &cost) ||
              !execution_arc_clear(obstacles_, arc.linear, 0., arc.angular,
                footprint.first, footprint.second, horizon) ||
              !execution_.native_clear(arc.linear, 0., arc.angular, horizon) ||
              !walking_arc_clear(pose, arc.linear, arc.angular, horizon))
            {continue;}
            // Extra steering is only for a clear passage. Retain a legal
            // original arc if the space does not allow the soft reserve.
            const bool original = arc.angular == ramp.angular || arc.angular == desired.angular;
            if (original && !chosen) {chosen = arc;}
            if (cost <= 0. && execution_.native_clear(arc.linear, 0., arc.angular, horizon, .025) &&
              execution_arc_clear(obstacles_, arc.linear, 0., arc.angular,
                footprint.first, footprint.second + .025, horizon))
            {
              chosen = arc;
              break;
            }
          }
          if (chosen) {
            geometry_msgs::msg::TwistStamped command;
            command.header = pose.header;
            command.twist.linear.x = chosen->linear;
            command.twist.angular.z = chosen->angular;
            in_rotation_ = false;
            path_turn_.reset();
            path_updated_ = false;
            last_angular_vel_ = chosen->angular;
            publish_diagnostic("detour_entry", command, 0.0);
            return command;
          }
        }
      }
    }
    if (path_updated_ || in_rotation_ || narrow) {
      const double threshold = in_rotation_ ? path_turn_handover_tolerance(
        disengage, min_rotation_speed_, max_angular_accel_, control_duration_, narrow) : engage;
      const bool tracking_arc = handoff_.tracking(heading, shortest_error, disengage);
      if (path_turn_.escape() &&
        path_turn_.remaining(shortest_error, yaw) * path_turn_.direction() <= 0.07)
      {
        path_turn_.reset();
        handoff_.blocked(heading);
        in_rotation_ = false;
        last_angular_vel_ = 0.0;
        geometry_msgs::msg::TwistStamped stopped;
        stopped.header = pose.header;
        publish_diagnostic("escape_complete", stopped, narrow_tolerance);
        return stopped;
      }
      const bool walking_arc = !in_rotation_ && !path_turn_.active() &&
        goal_distance > approach_distance_ && continue_walking_alignment(
          std::hypot(velocity.linear.x, velocity.linear.y), last_walking_speed_,
          now-last_walking_time_, shortest_error, walking_heading_limit_, narrow);
      if (std::abs(shortest_error) > threshold && !tracking_arc && !walking_arc) {
        in_rotation_ = true;
        if (auto command = path_alignment(
            pose, velocity.angular.z, heading, yaw, now, shortest_error, disengage,
            goal_distance > position_approach_distance_ + .15))
        {
          publish_diagnostic(!recovery_sequence_.empty() ? "turn_sequence" :
            command->twist.linear.x < 0. ? "turn_retreat" :
            command->twist.linear.x > 0. ? "turn_reposition" :
            path_turn_.alternative() ? "alternate_align" :
            narrow ? "corridor_align" : "path_align", *command, narrow_tolerance);
          return *command;
        }
        // A translating arc may fit when the quadruped cannot pivot in place.
        in_rotation_ = false;
        handoff_.blocked(heading);
      } else if (std::abs(shortest_error) <= threshold) {
        path_turn_.reset();
      }
      path_updated_ = false;
      if (in_rotation_) {
        RCLCPP_INFO(logger_, "Path aligned; handing over to path tracking");
      }
    }
    in_rotation_ = false;
    state_lock.unlock();
    costmap_lock.unlock();
    // TF failure and collision exceptions above propagate to ControllerServer
    // for a stop/retry. They must never silently abandon heading alignment.
    geometry_msgs::msg::TwistStamped command;
    try {
      command = primary_controller_->computeVelocityCommands(pose, velocity, goal_checker);
    } catch (const nav2_core::PlannerException &) {
      // A previously useful arc is no longer available. Reconsider checked
      // alignment on the next cycle instead of keeping a stale handover latch.
      std::lock_guard<std::mutex> lock(mutex_);
      handoff_.reset(); path_updated_ = true;
      last_walking_speed_ = 0.;
      throw;
    }
    const double speed = std::hypot(command.twist.linear.x, command.twist.linear.y);
    const double speed_limit = approach_speed_limit(
      goal_distance, pose_tolerance.position.x, approach_distance_, approach_speed_, speed);
    if (speed > speed_limit) {
      // Uniform scaling preserves the curvature of the collision-checked arc.
      const double ratio = speed_limit / speed;
      command.twist.linear.x *= ratio;
      command.twist.linear.y *= ratio;
      command.twist.angular.z *= ratio;
    }
    costmap_lock.lock();
    state_lock.lock();
    // Interpolation changes curvature, so test the exact smoothed arc against
    // fresh physical constraints AND the complete local costmap trajectory.
    // If smoothing would not fit, immediately use the newly selected arc.
    if (execution_.enabled && std::abs(command.twist.linear.y) < 1.e-6 &&
      std::hypot(velocity.linear.x,velocity.linear.y) >= .10)
    {
      const auto continuous = tracking_preference(
        command.twist.linear.x,command.twist.angular.z,last_walking_speed_,last_angular_vel_,
        current_time.seconds()-last_walking_time_,execution_.minimum_translation);
      double ramp_cost = 0., selected_cost = 0.;
      if ((std::abs(continuous.linear-command.twist.linear.x)>1.e-5 ||
        std::abs(continuous.angular-command.twist.angular.z)>1.e-5) &&
        continuous.linear >= execution_.minimum_translation &&
        continuous.linear <= approach_speed_limit(goal_distance,pose_tolerance.position.x,
          approach_distance_,approach_speed_,limits.linear) &&
        std::abs(continuous.angular) <= limits.angular &&
        execution_.allows(continuous.linear,0.,continuous.angular,&ramp_cost) &&
        (ramp_cost <= 0. || (execution_.allows(command.twist.linear.x,0.,
          command.twist.angular.z,&selected_cost) && ramp_cost <= selected_cost)) &&
        walking_arc_clear(pose,continuous.linear,continuous.angular,
          std::min(simulate_ahead_time_,goal_distance/continuous.linear)))
      {
        command.twist.linear.x=continuous.linear;
        command.twist.angular.z=continuous.angular;
      }
    }
    if (!execution_.allows(command.twist.linear.x, command.twist.linear.y,
      command.twist.angular.z))
    {
      handoff_.reset();
      path_updated_ = true;
      throw nav2_core::PlannerException("Selected command is not physically executable");
    }
    if (speed >= 0.10) {
      path_turn_.reset();
    } else if (path_turn_.stalled() && command.twist.angular.z * path_turn_.direction() > 0.) {
      last_angular_vel_ = 0.;
      throw nav2_core::PlannerException("Path tracking selected a turn with no measured progress");
    }
    last_angular_vel_ = command.twist.angular.z;
    publish_diagnostic(narrow ? "corridor_track" : "path_track", command, narrow_tolerance);
    return command;
  }

private:
  struct TurnReposition
  {
    double x, y, started, speed, yaw_rate, distance;
    bool finished{false};
  };

  std::optional<geometry_msgs::msg::TwistStamped> path_alignment(
    const geometry_msgs::msg::PoseStamped & pose, double measured_angular,
    double heading, double yaw, double now, double shortest_error, double tolerance,
    bool allow_reposition)
  {
    // Finish a committed, checked walking stage before choosing a new pivot.
    // Re-testing a full pivot on every tick used to interrupt the walk as
    // soon as one frame looked clear, then restart it on the next frame.
    if (!recovery_sequence_.empty()) {
      if (auto command=run_recovery_sequence(pose,now)) {return command;}
    }
    if (turn_reposition_ && !turn_reposition_->finished) {
      if (auto command=reposition_for_turn(pose,measured_angular,now,shortest_error)) {
        last_angular_vel_=command->twist.angular.z;return command;
      }
    }
    const double error = path_turn_.remaining(shortest_error, yaw);
    const bool continuing = path_turn_.active() && error * path_turn_.direction() > 0.;
    const bool stalled = continuing && path_turn_.stalled();
    const auto checked_command = [&](double turn, double target_tolerance)
      -> std::optional<geometry_msgs::msg::TwistStamped> {
        const double limit = checked_rotation_limit(
          turn, rotate_to_heading_angular_vel_, min_rotation_speed_, pose);
        if (limit <= 0.) {return std::nullopt;}
        const double direction = std::copysign(1., turn);
        if (last_angular_vel_ * direction < 0. || measured_angular * direction < -0.10) {
          last_angular_vel_ = 0.;
          geometry_msgs::msg::TwistStamped stopped;
          stopped.header = pose.header;
          return stopped;
        }
        try {
          return rotate(turn, target_tolerance, rotate_to_heading_angular_vel_,
            pose, min_rotation_speed_, limit);
        } catch (const RotationBlocked &) {
          return std::nullopt;
        }
      };
    // Fresh, geometrically clear commands can still fail to move the body.
    // After the measured progress timeout try a checked reposition/alternative
    // instead of indefinitely repeating a forward-side turn blocked downstream.
    if (!stalled) {
      if (auto command = checked_command(error, path_turn_.escape() ? 0.07 : tolerance)) {
        if (turn_reposition_) {turn_reposition_->finished = true;}
        if (!continuing && command->twist.angular.z != 0.) {
          path_turn_.start(heading, yaw, now, error);
        }
        return command;
      }
      // A direction rejected by geometry did not get a chance to move.
      // Re-evaluate both sides when fresh observations arrive.
      path_turn_.reset();
    }
    if (allow_reposition && !path_turn_.alternative()) {
      if (auto command = reposition_for_turn(pose, measured_angular, now, shortest_error)) {
        path_turn_.reset();
        last_angular_vel_ = command->twist.angular.z;
        return command;
      }
    }
    if (!path_turn_.alternative()) {
      const double alternate = PathAlignmentTurn::other_side(shortest_error, error);
      if (auto command = checked_command(alternate, std::min(0.07, tolerance))) {
        if (command->twist.angular.z != 0.) {
          path_turn_.start(heading, yaw, now, alternate, true);
        }
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 2000,
          "Path alignment: %s, switching to the checked %s turn",
          stalled ? "no measured yaw progress" : "preferred turn blocked",
          alternate < 0. ? "right" : "left");
        return command;
      }
    }
    if (allow_reposition && !recovery_sequence_failed_ && now-recovery_search_time_>.50 &&
      recovery_search_attempts_<2 && measured_speed_<.10 && std::abs(measured_angular)<.15) {
      recovery_search_time_=now;
      const auto path=find_recovery_sequence(pose,shortest_error);
      if (!path.empty()) {
        if (recovery_search_attempts_==0) {
          recovery_origin_x_=pose.pose.position.x;recovery_origin_y_=pose.pose.position.y;
        }
        ++recovery_search_attempts_;
        for (const auto & motion:path) {recovery_sequence_.push_back({motion});}
        path_turn_.reset();
        if (auto command=run_recovery_sequence(pose,now)) {return command;}
      }
    }
    if ((turn_reposition_ && turn_reposition_->speed < 0.) ||
      std::abs(shortest_error) > full_turn*.25) {
      // Do not fall back to a forward arc into the same narrow trap when a
      // retreat has expired or its endpoint becomes blocked. The measured
      // progress deadline requests a fresh route; all observations stay intact.
      geometry_msgs::msg::TwistStamped stopped;
      stopped.header=pose.header;
      return stopped;
    }
    return std::nullopt;
  }

  std::optional<geometry_msgs::msg::TwistStamped> reposition_for_turn(
    const geometry_msgs::msg::PoseStamped & pose, double measured_angular, double now,
    double turn)
  {
    if (!execution_.enabled || !execution_.front_observed || execution_.half_width <= 0.) {
      if (turn_reposition_) {turn_reposition_->finished = true;}
      return std::nullopt;
    }
    const auto & p = pose.pose.position;
    const auto checked = [&](double speed, double yaw_rate, double duration) {
        return (speed >= 0. || execution_.reverse_observed(std::abs(speed)*duration)) &&
               execution_.allows(speed, 0., yaw_rate) &&
               execution_arc_clear(obstacles_, speed, 0., yaw_rate,
                 execution_.half_length, execution_.half_width, duration) &&
               execution_.native_clear(speed,0.,yaw_rate,duration) &&
               walking_arc_clear(pose, speed, yaw_rate, duration);
      };
    const auto command = [&](double speed, double yaw_rate) {
        geometry_msgs::msg::TwistStamped result;
        result.header = pose.header;
        result.twist.linear.x = speed;
        result.twist.angular.z = yaw_rate;
        return result;
      };
    if (turn_reposition_) {
      auto & move = *turn_reposition_;
      if (execution_.recently_rejected(move.speed, 0., move.yaw_rate)) {move.finished = true;}
      if (move.finished) {return std::nullopt;}
      const double remaining = move.distance - std::hypot(p.x - move.x, p.y - move.y);
      if (remaining > .025 && now - move.started < move.distance/std::abs(move.speed)+1.) {
        if (checked(move.speed,move.yaw_rate,remaining/std::abs(move.speed))) {
          return command(move.speed,move.yaw_rate);
        }
        return command(0.,0.);  // A newly blocked retreat stops, never coasts.
      }
      move.finished = true;
      return std::nullopt;
    }
    // Wait for the previous pivot to settle before changing to a walking gait.
    if (std::abs(measured_angular) > .15) {return std::nullopt;}
    const double gait = std::max(.24, execution_.minimum_translation);
    const double direction = std::copysign(1., turn);
    // Prefer the existing forward adjustment. If it cannot open a pivot,
    // permit one bounded straight retreat only into measured rear space.
    for (const double speed : {gait,-gait}) {
      // A short pocket between front and rear corners can be missed by an
      // 8 cm step. Keep the long retreat options behind the same visibility check.
      for (const double distance : {.12, .13, .10, .15, .17, .20, .24, .28, .40, .60, .80}) {
        if (speed > 0. && distance > .28) {continue;}
        const double duration = distance / std::abs(speed);
        for (const double yaw_rate : {0., direction * .45, direction * .65, -direction * .45}) {
          if (speed < 0. && yaw_rate != 0.) {continue;}
          if (!checked(speed, yaw_rate, duration)) {continue;}
          const double angle = yaw_rate * duration;
          const double c = std::cos(angle), s = std::sin(angle);
          const double dx = yaw_rate == 0. ? speed*duration : speed * s / yaw_rate;
          const double dy = yaw_rate == 0. ? 0. : speed * (1. - c) / yaw_rate;
          std::vector<ObstaclePoint> at_end;
          const double radius = std::hypot(execution_.half_length+.03, execution_.half_width+.03);
          for (const auto & point : obstacles_) {
            const double x = point.x - dx, y = point.y - dy;
            if (x * x + y * y <= radius * radius) {
              at_end.push_back({c * x + s * y, -s * x + c * y});
            }
          }
          // Include the forward raw-sensor guard and the stopping-position
          // tolerance in the endpoint sweep. A body-only endpoint could still
          // be rejected by the live turn guard, sending the dog into the trap again.
          std::vector<ObstaclePoint> raw_end;
          for (const auto & point:execution_.raw) {
            const double x=point.x-dx,y=point.y-dy;
            raw_end.push_back({c*x+s*y,-s*x+c*y});
          }
          const double remaining_turn = std::remainder(turn - angle, full_turn);
          // Accept only walks that open the intended pivot at the predicted endpoint.
          // Recheck that pivot against live observations before commanding it.
          if (!execution_arc_clear(at_end, 0., 0., remaining_turn,
              execution_.half_length, execution_.half_width, 1.)) {continue;}
          std::vector<ObstaclePoint> native_end;
          for (const auto & point:execution_.native) {
            const double x=point.x-dx,y=point.y-dy;
            native_end.push_back({c*x+s*y,-s*x+c*y});
          }
          if (!execution_arc_clear(native_end,0.,0.,remaining_turn,
              execution_.native_length(),execution_.native_width(),1.)) {continue;}
          if (!reposition_pivot_clear(at_end, remaining_turn,
              execution_.half_length, execution_.half_width)) {continue;}
          if (execution_.near_guard_half_width>0. && std::isfinite(execution_arc_contact_time(
              raw_end,0.,0.,remaining_turn,
              (execution_.near_guard_end-execution_.near_guard_start)*.5+.03,
              execution_.near_guard_half_width+.03,1.,
              (execution_.near_guard_start+execution_.near_guard_end)*.5,true))) {continue;}
          turn_reposition_ = TurnReposition{p.x, p.y, now, speed, yaw_rate, distance};
          return command(speed, yaw_rate);
        }
      }
    }
    return std::nullopt;
  }

  struct RecoveryStage
  {
    RecoveryMotion motion;
    bool started{false};
    double x{0.},y{0.},yaw{0.},time{0.};
  };

  ExecutionContext recovery_context(const RecoveryPose & pose) const
  {
    auto context=execution_;
    const double c=std::cos(pose.yaw),s=std::sin(pose.yaw);
    for (auto * points:{&context.raw,&context.memory,&context.native,&context.points,&context.observed_rays}) {
      for (auto & p:*points) {
        const double x=p.x-pose.x,y=p.y-pose.y;p.x=c*x+s*y;p.y=-s*x+c*y;
      }
    }
    return context;
  }

  std::vector<RecoveryMotion> find_recovery_sequence(
    const geometry_msgs::msg::PoseStamped & pose,double turn)
  {
    const double yaw=tf2::getYaw(pose.pose.orientation);
    const auto world_pose=[&](const RecoveryPose & relative) {
      auto p=pose;
      p.pose.position.x+=std::cos(yaw)*relative.x-std::sin(yaw)*relative.y;
      p.pose.position.y+=std::sin(yaw)*relative.x+std::cos(yaw)*relative.y;
      p.pose.orientation.z=std::sin((yaw+relative.yaw)*.5);
      p.pose.orientation.w=std::cos((yaw+relative.yaw)*.5);
      p.pose.orientation.x=p.pose.orientation.y=0.;return p;
    };
    const auto edge=[&](const RecoveryPose & relative,const RecoveryMotion & motion) {
      const auto context=recovery_context(relative);
      const auto v=motion.speed,w=motion.yaw_rate,t=motion.duration;
      // A geometrically empty arc may still end in a braking/slowdown trap.
      // Check command feasibility along it, not only at its starting pose.
      for (double fraction:{.5,1.}) {
        const auto sample=recovery_context(recovery_endpoint(relative,{v,w,t*fraction}));
        if (!sample.allows(v,0.,w)) {return false;}
      }
      return (v>=0. || context.reverse_observed(std::abs(v)*t)) &&
        context.allows(v,0.,w) &&
        execution_arc_clear(context.points,v,0.,w,context.half_length+.01,context.half_width+.01,t) &&
        context.native_clear(v,0.,w,t,.01) &&
        (context.near_guard_half_width<=0. || !std::isfinite(execution_arc_contact_time(
          context.raw,v,0.,w,(context.near_guard_end-context.near_guard_start)*.5,
          context.near_guard_half_width,t,(context.near_guard_start+context.near_guard_end)*.5,true))) &&
        walking_arc_clear(world_pose(relative),v,w,t);
    };
    const auto finish=[&](const RecoveryPose & relative,double remaining) {
      auto context=recovery_context(relative);
      return context.pivot_clear(remaining,.03) && walking_arc_clear(world_pose(relative),0.,remaining,1.);
    };
    return search_turn_recovery(turn,edge,finish);
  }

  std::optional<geometry_msgs::msg::TwistStamped> run_recovery_sequence(
    const geometry_msgs::msg::PoseStamped & pose,double now)
  {
    geometry_msgs::msg::TwistStamped command;command.header=pose.header;
    while (!recovery_sequence_.empty()) {
      auto & stage=recovery_sequence_.front();
      const double yaw=tf2::getYaw(pose.pose.orientation);
      if (!stage.started) {
        stage.started=true;stage.x=pose.pose.position.x;stage.y=pose.pose.position.y;
        stage.yaw=yaw;stage.time=now;
      }
      const auto & m=stage.motion;
      if (execution_.recently_rejected(m.speed, 0., m.yaw_rate)) {
        recovery_sequence_.clear();
        return std::nullopt;
      }
      const double moved=m.speed==0. ?
        std::copysign(1.,m.yaw_rate)*std::remainder(yaw-stage.yaw,full_turn) :
        std::hypot(pose.pose.position.x-stage.x,pose.pose.position.y-stage.y);
      const double target=m.speed==0. ? std::abs(m.yaw_rate)*m.duration :
        (m.yaw_rate==0. ? std::abs(m.speed)*m.duration :
        2.*std::abs(m.speed/m.yaw_rate)*std::sin(std::abs(m.yaw_rate*m.duration)*.5));
      if (moved>=target-(m.speed==0.?.025:.015)) {
        recovery_sequence_.pop_front();continue; // No artificial zero between walking stages.
      }
      if (now-stage.time>m.duration+2.0) {
        recovery_sequence_.clear();recovery_sequence_failed_=true;
        return command;
      }
      double vx=m.speed,wz=m.yaw_rate;
      if (vx>0.) {
        const auto smooth=continuous_walking_command(vx,wz,last_walking_speed_,
          last_angular_vel_,now-last_walking_time_);
        vx=smooth.linear;wz=smooth.angular;
      }
      const double remaining=std::max(.15,m.duration*(1.-std::clamp(moved/target,0.,1.)));
      if ((vx<0. && !execution_.reverse_observed(std::abs(vx)*remaining)) ||
        !execution_.allows(vx,0.,wz) ||
        !execution_arc_clear(obstacles_,vx,0.,wz,execution_.half_length,execution_.half_width,remaining) ||
        !execution_.native_clear(vx,0.,wz,remaining) ||
        (execution_.near_guard_half_width>0. && std::isfinite(execution_arc_contact_time(
          execution_.raw,vx,0.,wz,(execution_.near_guard_end-execution_.near_guard_start)*.5,
          execution_.near_guard_half_width,remaining,
          (execution_.near_guard_start+execution_.near_guard_end)*.5,true))) ||
        !walking_arc_clear(pose,vx,wz,remaining)) {
        return command; // Fresh intrusion/visibility loss stops immediately.
      }
      command.twist.linear.x=vx;command.twist.angular.z=wz;
      last_angular_vel_=wz;return command;
    }
    return std::nullopt;
  }

  std::pair<geometry_msgs::msg::PoseStamped, geometry_msgs::msg::PoseStamped> sampled_path(
    const geometry_msgs::msg::PoseStamped & pose, const rclcpp::Time & now, double lookahead)
  {
    // A fixed old path start becomes irrelevant while walking between replans.
    // Sample by arc length from the closest path point, in the current frame.
    const auto local_pose = latest_path_pose(*tf_, pose, current_path_.header.frame_id,
      now, max_transform_age_);
    std::size_t closest = 0;
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < current_path_.poses.size(); ++i) {
      const auto & p = current_path_.poses[i].pose.position;
      const double distance = std::hypot(p.x - local_pose.pose.position.x,
        p.y - local_pose.pose.position.y);
      if (distance < best) {best = distance; closest = i;}
    }
    // A raw planner topic can contain failed candidates, a previous
    // goal or a path already travelled. Publish only the controller suffix.
    if (tracking_path_->get_subscription_count() &&
      (now.seconds() < last_path_publish_ || now.seconds() - last_path_publish_ >= .20))
    {
      nav_msgs::msg::Path remaining_path;
      remaining_path.header = current_path_.header;
      remaining_path.header.stamp = now;
      remaining_path.poses.assign(current_path_.poses.begin() + closest, current_path_.poses.end());
      tracking_path_->publish(remaining_path);
      last_path_publish_ = now.seconds();
    }
    auto start = current_path_.poses[closest];
    auto sample = start;
    double remaining = lookahead;
    for (std::size_t i = closest + 1; i < current_path_.poses.size(); ++i) {
      const auto & next = current_path_.poses[i];
      const double length = std::hypot(next.pose.position.x - sample.pose.position.x,
        next.pose.position.y - sample.pose.position.y);
      if (length > remaining && length > 1.e-6) {
        sample.pose.position.x += remaining / length * (next.pose.position.x - sample.pose.position.x);
        sample.pose.position.y += remaining / length * (next.pose.position.y - sample.pose.position.y);
        break;
      }
      remaining -= length; sample = next;
    }
    // At the final path point use its preceding tangent rather than atan2(0,0).
    if (closest > 0 && std::hypot(sample.pose.position.x - start.pose.position.x,
      sample.pose.position.y - start.pose.position.y) < 1.e-6)
    {start = current_path_.poses[closest - 1];}
    start.header.frame_id = sample.header.frame_id = current_path_.header.frame_id;
    return {latest_path_pose(*tf_, start, pose.header.frame_id, now, max_transform_age_),
      latest_path_pose(*tf_, sample, pose.header.frame_id, now, max_transform_age_)};
  }

  void publish_diagnostic(const std::string & mode,
    const geometry_msgs::msg::TwistStamped & command, double heading_tolerance)
  {
    const double now = clock_->now().seconds();
    // Recovery in reverse must never seed the next forward walking ramp.
    last_walking_speed_ = std::max(0., command.twist.linear.x);
    last_walking_time_ = now;
    if (mode == last_mode_ && now - last_diagnostic_ < 0.5) {return;}
    last_mode_ = mode; last_diagnostic_ = now;
    std::ostringstream out;
    out << "{\"mode\":\"" << mode << "\",\"corridor\":" << (corridor_.detected ? "true" : "false")
        << ",\"corridor_width\":" << corridor_.width()
        << ",\"heading_tolerance\":" << heading_tolerance
        << ",\"recovery_stages\":" << recovery_sequence_.size()
        << ",\"command\":[" << command.twist.linear.x << ',' << command.twist.angular.z << "]}";
    std_msgs::msg::String message; message.data = out.str(); diagnostics_->publish(message);
  }

  bool rotation_clear(double error,double velocity,const geometry_msgs::msg::PoseStamped & pose)
  {
    if (!execution_.allows(0.0, 0.0, velocity)) {return false;}
    if (execution_.enabled && !execution_.pivot_clear(std::copysign(std::abs(error),velocity)))
    {
      return false;
    }
    const double yaw=tf2::getYaw(pose.pose.orientation);
    for (const double offset:rotation_sweep(error,velocity,simulate_ahead_time_)) {
      const double cost=collision_checker_->footprintCostAtPose(
        pose.pose.position.x,pose.pose.position.y,yaw+offset,costmap_ros_->getRobotFootprint());
      if (cost<0. || cost>=nav2_costmap_2d::LETHAL_OBSTACLE ||
          (cost==nav2_costmap_2d::NO_INFORMATION && costmap_ros_->getLayeredCostmap()->isTrackingUnknown()))
        return false;
    }
    return true;
  }

  double checked_rotation_limit(double error,double maximum,double minimum,
    const geometry_msgs::msg::PoseStamped & pose)
  {
    maximum = std::min(maximum, turn_speed_limit_);
    // A blocked far-future sweep at maximum yaw must not immediately abandon
    // stable path alignment for a jittering DWB arc. Try slower complete
    // footprint-checked sweeps first; retain the selected turning direction.
    for(double factor:{1.,.85,.70,.55}) {
      const double limit=std::max(std::min(minimum,maximum),maximum*factor);
      if(rotation_clear(error,std::copysign(limit,error),pose))return limit;
    }
    const double floor=std::min(minimum,maximum);
    return rotation_clear(error,std::copysign(floor,error),pose) ? floor : 0.;
  }

  std::optional<geometry_msgs::msg::TwistStamped> approach_position(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::PoseStamped & goal, double distance, double tolerance, double forward_speed)
  {
    const double yaw = tf2::getYaw(pose.pose.orientation);
    const double heading = std::atan2(goal.pose.position.y-pose.pose.position.y,
      goal.pose.position.x-pose.pose.position.x);
    const double bearing = direction_.error(angles::shortest_angular_distance(yaw, heading));
    const double error = position_approach_error(bearing, distance, tolerance);
    const auto footprint = execution_.enabled ?
      std::make_pair(execution_.half_length, execution_.half_width) :
      footprint_half_extents(costmap_ros_->getRobotFootprint());
    const auto limits = clearance_limits(obstacles_, footprint.first, footprint.second);
    const double gait_speed = execution_.enabled ? execution_.minimum_translation : approach_speed_;
    // Carry established forward motion into the final arc. Bound it by
    // remaining stopping distance and the same local clearance as tracking.
    const double terminal = approach_speed_limit(
      distance, tolerance, position_approach_distance_, gait_speed, approach_speed_);
    const double stopping_limit = std::sqrt(gait_speed * gait_speed +
      2.0 * .60 * std::max(0.0, distance - tolerance));
    const double vx = std::min({limits.linear, stopping_limit, std::max(terminal, forward_speed)});
    const double align_threshold = terminal_turn_ ? angular_disengage_threshold_ : angular_dist_threshold_;
    if (std::abs(error) <= align_threshold) {
      for (const double speed : {vx, terminal, gait_speed}) {
        if (speed > vx) {continue;}
        const double command_yaw = position_approach_yaw_rate(
          bearing, distance, tolerance, speed, std::min(.55, limits.angular));
        const double entry = approach_entry_time(bearing, distance, speed, command_yaw, tolerance);
        if (!std::isfinite(entry)) {continue;}
        if (execution_.allows(speed, 0., command_yaw) &&
          walking_arc_clear(pose, speed, command_yaw, entry))
        {
          terminal_turn_ = false;
          geometry_msgs::msg::TwistStamped command;
          command.header = pose.header;
          command.twist.linear.x = speed;
          command.twist.angular.z = command_yaw;
          return command;
        }
      }
    }
    if (std::abs(error) > 1.e-4) {
      try {
        auto command = rotate(error, position_alignment_tolerance(error, angular_disengage_threshold_),
          rotate_to_heading_angular_vel_, pose, min_rotation_speed_);
        terminal_turn_ = true;
        return command;
      } catch (const RotationBlocked &) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  bool walking_arc_clear(
    const geometry_msgs::msg::PoseStamped & pose, double vx, double wz, double duration)
  {
    const double yaw = tf2::getYaw(pose.pose.orientation);
    const int steps = std::max(1, static_cast<int>(std::ceil(duration/.025)));
    for (int i = 0; i <= steps; ++i) {
      const double t = duration*i/steps;
      const double dx = std::abs(wz) < 1.e-6 ? vx*t : vx*std::sin(wz*t)/wz;
      const double dy = std::abs(wz) < 1.e-6 ? 0.0 : vx*(1.0-std::cos(wz*t))/wz;
      const double cost = collision_checker_->footprintCostAtPose(
        pose.pose.position.x+std::cos(yaw)*dx-std::sin(yaw)*dy,
        pose.pose.position.y+std::sin(yaw)*dx+std::cos(yaw)*dy,
        yaw+wz*t, costmap_ros_->getRobotFootprint());
      if (cost < 0.0 || cost >= nav2_costmap_2d::LETHAL_OBSTACLE) {
        return false;
      }
    }
    return true;
  }

  geometry_msgs::msg::TwistStamped rotate(
    double error, double tolerance, double maximum,
    const geometry_msgs::msg::PoseStamped & pose, double minimum,
    std::optional<double> checked_limit = std::nullopt)
  {
    geometry_msgs::msg::TwistStamped command;
    command.header = pose.header;
    const double previous = std::isfinite(last_angular_vel_) &&
      std::abs(last_angular_vel_) <= rotate_to_heading_angular_vel_ ? last_angular_vel_ : 0.0;
    const double checked_maximum = checked_limit ? *checked_limit :
      checked_rotation_limit(error, maximum, minimum, pose);
    if(checked_maximum<=0.)throw RotationBlocked();
    command.twist.angular.z = rotation_velocity(
      error, tolerance, previous, checked_maximum, minimum, rotation_gain_,
      max_angular_accel_, control_duration_);
    // A tighter passage can lower the checked limit in one frame. Do not
    // keep ramping from a faster pivot that no longer fits the sweep.
    command.twist.angular.z = std::clamp(command.twist.angular.z, -checked_maximum, checked_maximum);
    // Check both turning directions through the same angle. The inherited
    // Humble check uses a signed stopping comparison which is asymmetric.
    // Reserve the turn at its requested maximum speed from the first ramp
    // sample. Checking only that tiny first command misses the future corner
    // sweep until the quadruped is already too close to stop its gait.
    const double sweep_velocity = std::copysign(std::max(checked_maximum,
      std::abs(command.twist.angular.z)),command.twist.angular.z);
    if (command.twist.angular.z * error < 0. && !rotation_clear(error, sweep_velocity, pose))
      throw RotationBlocked();
    last_angular_vel_ = command.twist.angular.z;
    return command;
  }

  RearTurnDirection direction_;
  PathAlignmentTurn path_turn_;
  GoalCapture goal_capture_;
  geometry_msgs::msg::PoseStamped last_goal_;
  bool have_goal_{false};
  RearTurnDirection goal_direction_;
  double min_rotation_speed_{0.55};
  double final_rotation_speed_{0.60};
  double rotation_gain_{1.8};
  double max_transform_age_{0.8};
  double min_final_rotation_speed_{0.50};
  double goal_hysteresis_{0.12}, goal_identity_{0.15};
  double approach_distance_{0.90}, approach_speed_{0.24};
  double passing_speed_{0.55};
  double position_approach_distance_{0.30};
  bool terminal_turn_{false};
  AlignmentHandoff handoff_;
  std::optional<TurnReposition> turn_reposition_;
  std::deque<RecoveryStage> recovery_sequence_;
  double recovery_search_time_{-1.e30},measured_speed_{0.};
  double recovery_origin_x_{0.},recovery_origin_y_{0.};
  int recovery_search_attempts_{0};
  bool recovery_sequence_failed_{false};
  std::unique_ptr<ExecutionSafety> execution_safety_;
  ExecutionContext execution_;
  Corridor corridor_;
  SmoothCautionLimits walking_caution_,turn_caution_;
  std::vector<ObstaclePoint> obstacles_;
  bool corridor_enabled_{true};
  int corridor_misses_{0};
  double corridor_max_width_{1.2}, corridor_margin_{0.02}, turn_speed_limit_{1.55};
  double walking_heading_limit_{.95}, last_walking_speed_{0.}, last_walking_time_{-1.e30};
  std::string last_mode_;
  double last_diagnostic_{-1.e30};
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr tracking_path_;
  double last_path_publish_{-1.e30};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diagnostics_;
};

}  // namespace go2_navigation

PLUGINLIB_EXPORT_CLASS(go2_navigation::StableRotationShim, nav2_core::Controller)
