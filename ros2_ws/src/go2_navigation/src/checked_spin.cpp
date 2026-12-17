// Recovery uses the same observed full-body geometry as path alignment.
#include "nav2_behaviors/plugins/spin.hpp"
#include "nav2_util/robot_utils.hpp"
#include "tf2/utils.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "go2_navigation/execution_safety.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace go2_navigation
{
class CheckedSpin : public nav2_behaviors::Spin
{
public:
  void onConfigure() override
  {
    Spin::onConfigure();
    safety_ = std::make_unique<ExecutionSafety>(node_.lock(),behavior_name_,robot_base_frame_);
    configured_max_ = max_rotational_vel_;
    configured_min_ = min_rotational_vel_;
  }

  nav2_behaviors::Status onRun(
    const std::shared_ptr<const nav2_behaviors::SpinAction::Goal> goal) override
  {
    max_rotational_vel_ = configured_max_;
    min_rotational_vel_ = configured_min_;
    if (safety_->enabled() && !check(goal->target_yaw)) {return blocked();}
    progress_time_ = clock_->now().seconds();
    progress_yaw_ = 0.;
    return Spin::onRun(goal);
  }

  nav2_behaviors::Status onCycleUpdate() override
  {
    if (safety_->enabled()) {
      geometry_msgs::msg::PoseStamped pose;
      if (!nav2_util::getCurrentPose(pose,*tf_,global_frame_,robot_base_frame_,transform_tolerance_)) {
        return blocked();
      }
      const double accumulated = relative_yaw_ + std::remainder(
        tf2::getYaw(pose.pose.orientation)-prev_yaw_,2.*M_PI);
      const double remaining = cmd_yaw_-accumulated;
      if (std::abs(remaining) > .01 && !check(remaining)) {return blocked();}
      const double now = clock_->now().seconds();
      if (std::abs(accumulated-progress_yaw_) >= .04) {
        progress_yaw_=accumulated; progress_time_=now;
      } else if (now-progress_time_ > 2.0 && std::abs(remaining) > .05) {
        RCLCPP_WARN(logger_,"Recovery turn made no measured progress; trying another recovery");
        return blocked();
      }
    }
    return Spin::onCycleUpdate();
  }

private:
  bool check(double remaining)
  {
    geometry_msgs::msg::PoseStamped pose;
    if (!nav2_util::getCurrentPose(pose,*tf_,global_frame_,robot_base_frame_,transform_tolerance_)) {
      return false;
    }
    const auto & p=pose.pose.position;
    const auto context=safety_->snapshot(global_frame_,p.x,p.y,tf2::getYaw(pose.pose.orientation));
    if (!context.ready) {
      RCLCPP_WARN(logger_, "Recovery turn unavailable: stale or missing observations");
      return false;
    }
    if (!context.pivot_clear(remaining)) {
      const auto blocked_by = [&](const auto & points) {
          return !execution_arc_clear(points, 0., 0., remaining,
            context.half_length, context.half_width, 1.);
        };
      RCLCPP_WARN(logger_,
        "Recovery sweep %.2f rad blocked: scan=%d memory=%d native=%d forward_guard=%d",
        remaining, blocked_by(context.raw), blocked_by(context.memory),
        !context.native_clear(0., 0., remaining, 1.),
        context.near_guard_half_width > 0. && std::isfinite(execution_arc_contact_time(
          context.raw, 0., 0., remaining, (context.near_guard_end-context.near_guard_start)*.5,
          context.near_guard_half_width, 1., (context.near_guard_start+context.near_guard_end)*.5, true)));
      return false;
    }
    // Check a gait-feasible speed before publishing any recovery command.
    // The final gate still independently checks every command and new return.
    const auto limits=clearance_limits(context.points,context.half_length,context.half_width,true);
    const double upper=std::min(configured_max_,limits.angular);
    for (double speed : {upper,upper*.85,upper*.70,.50}) {
      if (speed < .50 || speed > upper) {continue;}
      if (context.allows(0.,0.,std::copysign(speed,remaining))) {
        max_rotational_vel_=speed; min_rotational_vel_=std::min(speed,std::max(.50,configured_min_));
        return true;
      }
    }
    RCLCPP_WARN(logger_, "Recovery turn has no executable yaw rate up to %.2f rad/s", upper);
    return false;
  }
  nav2_behaviors::Status blocked()
  {
    stopRobot();
    RCLCPP_WARN(logger_,"Recovery turn rejected by full-body observation/progress check");
    return nav2_behaviors::Status::FAILED;
  }
  std::unique_ptr<ExecutionSafety> safety_;
  double configured_max_{1.},configured_min_{.5},progress_time_{0.},progress_yaw_{0.};
};
}
PLUGINLIB_EXPORT_CLASS(go2_navigation::CheckedSpin,nav2_core::Behavior)
