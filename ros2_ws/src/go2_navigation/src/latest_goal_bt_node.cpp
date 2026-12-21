// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include "rclcpp/rclcpp.hpp"
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <chrono>

#include "behaviortree_cpp_v3/action_node.h"
#include "behaviortree_cpp_v3/decorator_node.h"
#include "behaviortree_cpp_v3/bt_factory.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace go2_navigation
{

// A navigation goal is a spatial reference in map, not an observation at the
// instant it was clicked. LIO anchors its selected point once in the
// continuous frame; ordinary map navigation uses the latest transform. Both
// avoid expiring a spatial goal with TF history. Keep the original input
// intact so a new user click is detected independently of replanning.
class LatestGoalPose : public BT::SyncActionNode
{
public:
  LatestGoalPose(const std::string & name, const BT::NodeConfiguration & config)
  : BT::SyncActionNode(name, config),
    tf_(config.blackboard->get<std::shared_ptr<tf2_ros::Buffer>>("tf_buffer")) {}

  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<geometry_msgs::msg::PoseStamped>("input"),
      BT::OutputPort<geometry_msgs::msg::PoseStamped>("output"),
      BT::InputPort<bool>("position_only_approach", false, "Use the travel bearing for position-only arrival"),
      BT::InputPort<bool>("refresh_bearing", false, "Recompute travel yaw for an already anchored XY"),
      BT::InputPort<std::string>("anchor_frame", "", "Hold clicked point in this continuous frame")};
  }

  BT::NodeStatus tick() override
  {
    geometry_msgs::msg::PoseStamped goal;
    if (!getInput("input", goal) || goal.header.frame_id.empty()) {
      return BT::NodeStatus::FAILURE;
    }
    std::string anchor;
    getInput("anchor_frame", anchor);
    if (!anchor.empty()) {
      // Refresh only from a goal that has already been fixed in odometry.
      // A later map correction must never move the original clicked XY.
      bool refresh = false;
      getInput("refresh_bearing", refresh);
      if (!have_goal_ || goal != original_ || (refresh && goal.header.frame_id == anchor)) {
        try {
          // On first use, honour the click timestamp if present; later map
          // corrections cannot move the selected physical point mid-goal.
          anchored_ = goal.header.frame_id == anchor ? goal :
            tf_->transform(goal, anchor, tf2::durationFromSec(.2));
          anchored_.header.stamp = builtin_interfaces::msg::Time();
          bool position_only = false;
          getInput("position_only_approach", position_only);
          if (position_only) {
            const auto base = tf_->lookupTransform(anchor, "base_link", tf2::TimePointZero);
            const double dx = anchored_.pose.position.x - base.transform.translation.x;
            const double dy = anchored_.pose.position.y - base.transform.translation.y;
            const double bearing = std::atan2(dy, dx);
            if (std::hypot(dx, dy) > .10) {
              tf2::Quaternion arrival;
              arrival.setRPY(0., 0., bearing);
              anchored_.pose.orientation = tf2::toMsg(arrival);
            }
          }
          original_ = goal;
          have_goal_ = true;
        } catch (const tf2::TransformException &) {
          return BT::NodeStatus::FAILURE;
        }
      }
      goal = anchored_;
    } else {
      goal.header.stamp = builtin_interfaces::msg::Time();
    }
    setOutput("output", goal);
    return BT::NodeStatus::SUCCESS;
  }

private:
  std::shared_ptr<tf2_ros::Buffer> tf_;
  geometry_msgs::msg::PoseStamped original_, anchored_;
  bool have_goal_{false};
};

// A nearby position-only click needs no terminal heading manoeuvre.
// This node only proposes geometry. The tree checks the entire swept path
// with IsPathValid before allowing RememberPlanningGoal to commit it.
class ShortArrivalPath : public BT::SyncActionNode
{
public:
  using Pose = geometry_msgs::msg::PoseStamped;
  ShortArrivalPath(const std::string & name, const BT::NodeConfiguration & config)
  : BT::SyncActionNode(name, config),
    tf_(config.blackboard->get<std::shared_ptr<tf2_ros::Buffer>>("tf_buffer")),
    clock_(config.blackboard->get<rclcpp::Node::SharedPtr>("node")->get_clock()) {}

  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<Pose>("goal"),
      BT::InputPort<nav_msgs::msg::Path>("remaining"),
      BT::OutputPort<nav_msgs::msg::Path>("candidate")};
  }

  BT::NodeStatus tick() override
  {
    Pose goal;
    if (!getInput("goal", goal) || goal.header.frame_id != "odom_lio") {
      return BT::NodeStatus::FAILURE;
    }
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_->lookupTransform(goal.header.frame_id, "base_link", tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return BT::NodeStatus::FAILURE;
    }
    const double age = (clock_->now() -
      rclcpp::Time(tf.header.stamp, clock_->get_clock_type())).seconds();
    const auto & start = tf.transform.translation;
    const double dx = goal.pose.position.x - start.x;
    const double dy = goal.pose.position.y - start.y;
    const double length = std::hypot(dx, dy);
    tf2::Quaternion q;
    tf2::fromMsg(tf.transform.rotation, q);
    if (!std::isfinite(length) || length < .01 || length > 4.0 ||
      age < -.05 || age > .25 || !std::isfinite(q.length2()) || std::abs(q.length2()-1.) > .001)
    {
      return BT::NodeStatus::FAILURE;
    }
    const auto axis = tf2::quatRotate(q, tf2::Vector3(1., 0., 0.));
    const double yaw = std::atan2(axis.y(), axis.x());
    const double bearing = std::atan2(dy, dx);
    const double turn = std::remainder(bearing - yaw, 2. * std::acos(-1.));
    // For a position-only click off the current heading, prefer a checked
    // pivot and straight segment within the same 4 m validation window.
    // Leave already aligned longer drives to the lattice planner.
    if (config().input_ports.count("remaining")) {
      // Never compare against the already traversed part of a route. A
      // shortcut is only a proposal: IsPathValid must verify the entire pivot
      // and translation before it can replace a valid executable path.
      nav_msgs::msg::Path remaining;
      if (!getInput("remaining", remaining) || remaining.header.frame_id != goal.header.frame_id ||
        remaining.poses.size() < 2) {return BT::NodeStatus::FAILURE;}
      const auto & first = remaining.poses.front().pose.position;
      if (std::hypot(first.x - start.x, first.y - start.y) > .30) {
        return BT::NodeStatus::FAILURE;
      }
      double distance = 0.;
      for (size_t i = 1; i < remaining.poses.size(); ++i) {
        const auto & a = remaining.poses[i-1].pose.position;
        const auto & b = remaining.poses[i].pose.position;
        distance += std::hypot(b.x-a.x, b.y-a.y);
      }
      // Hysteresis keeps a healthy route stable across successive ticks.
      if (!std::isfinite(distance) || distance < length + std::max(.30, .20 * length)) {
        return BT::NodeStatus::FAILURE;
      }
    } else if (length > .80 && std::abs(turn) < .10) {
      return BT::NodeStatus::FAILURE;
    }
    nav_msgs::msg::Path path;
    path.header = goal.header;
    path.header.stamp = tf.header.stamp;
    auto pose = goal;
    pose.header = path.header;
    pose.pose.position.x = start.x;
    pose.pose.position.y = start.y;
    // At most 1.7 cm corner travel per pivot sample, and half a grid
    // cell per translation sample. Keep the exact original final XY.
    const int pivot = std::max(1, static_cast<int>(std::ceil(std::abs(turn) / .04)));
    const int steps = static_cast<int>(std::ceil(length / .02));
    for (int i = 0; i <= pivot; ++i) {
      q.setRPY(0., 0., yaw + turn * i / pivot);
      pose.pose.orientation = tf2::toMsg(q);
      path.poses.push_back(pose);
    }
    for (int i = 1; i <= steps; ++i) {
      pose.pose.position.x = start.x + dx * i / steps;
      pose.pose.position.y = start.y + dy * i / steps;
      path.poses.push_back(pose);
    }
    path.poses.back().pose.position = goal.pose.position;
    setOutput("candidate", path);
    return BT::NodeStatus::SUCCESS;
  }

private:
  std::shared_ptr<tf2_ros::Buffer> tf_;
  rclcpp::Clock::SharedPtr clock_;
};

// After a failed direct plan, try one alternative per recovery attempt.
// Keep path identity and the final distance check anchored to the click.
class RetryArrivalHeading : public BT::DecoratorNode
{
public:
  using BT::DecoratorNode::DecoratorNode;
  using Pose = geometry_msgs::msg::PoseStamped;
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<Pose>("request"), BT::InputPort<Pose>("goal"),
      BT::InputPort<double>("approach_offset", 0., "Bounded by half the position tolerance"),
      BT::OutputPort<std::vector<Pose>>("route"),
      BT::OutputPort<Pose>("candidate")};
  }

  BT::NodeStatus tick() override
  {
    Pose request, goal;
    if (!getInput("request", request) || !getInput("goal", goal) ||
      goal.header.frame_id.empty())
    {
      resetChild();
      return BT::NodeStatus::FAILURE;
    }
    // The current travel bearing changes slightly even when standing.
    // Only a new request or a different anchored position resets the search.
    if (request != request_ || goal.header.frame_id != goal_.header.frame_id ||
      goal.pose.position != goal_.pose.position)
    {
      resetChild();
      request_ = request;
      goal_ = goal;
      attempt_ = 0;
    }
    // The tree tries the exact direct route first on every replan.
    // Check four other headings at that same XY before shifting the endpoint.
    static constexpr std::array<double, 12> offsets{
      45., -45., 90., -90., -45., 45., -90., 90., -22.5, 22.5, -67.5, 67.5};
    double offset = 0.;
    if (!getInput("approach_offset", offset) || !std::isfinite(offset) ||
      offset < 0. || offset > .05)
    {
      resetChild();
      return BT::NodeStatus::FAILURE;
    }
    tf2::Quaternion base, delta;
    tf2::fromMsg(goal.pose.orientation, base);
    delta.setRPY(0., 0., offsets[attempt_] * std::acos(-1.) / 180.);
    const auto arrival = delta * base;
    goal.pose.orientation = tf2::toMsg(arrival);
    if (attempt_ >= 4) {
      // Measure from the original click each time. Never accumulate offsets.
      const auto direct = tf2::quatRotate(base, tf2::Vector3(1., 0., 0.));
      goal.pose.position.x -= offset * direct.x();
      goal.pose.position.y -= offset * direct.y();
    }
    // Line up before the nose reaches the obstruction. Both legs are
    // checked by the same lattice planner before the path is committed.
    Pose entry = goal;
    const auto forward = tf2::quatRotate(arrival, tf2::Vector3(1., 0., 0.));
    entry.pose.position.x -= .72 * forward.x();
    entry.pose.position.y -= .72 * forward.y();
    setOutput("route", std::vector<Pose>{entry, goal});
    setOutput("candidate", goal);
    setStatus(BT::NodeStatus::RUNNING);
    const auto result = child_node_->executeTick();
    if (result == BT::NodeStatus::FAILURE) {
      attempt_ = (attempt_ + 1) % offsets.size();
    }
    // A successful detour keeps its arrival heading on the next replan.
    // RUNNING and cancellation never consume retries.
    return result;
  }

private:
  Pose request_, goal_;
  std::size_t attempt_{0};
};

// Connect the lattice cell centre to the requested XY in the same cell.
// The tree validates these footprint poses before committing the path.
class ConnectLatticeGoal : public BT::SyncActionNode
{
public:
  using BT::SyncActionNode::SyncActionNode;
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<nav_msgs::msg::Path>("candidate"),
      BT::InputPort<geometry_msgs::msg::PoseStamped>("goal"),
      BT::InputPort<double>("maximum_offset"),
      BT::OutputPort<nav_msgs::msg::Path>("path"),
      BT::OutputPort<nav_msgs::msg::Path>("connection")};
  }

  BT::NodeStatus tick() override
  {
    nav_msgs::msg::Path path, connection;
    geometry_msgs::msg::PoseStamped goal;
    double maximum;
    if (!getInput("candidate", path) || !getInput("goal", goal) ||
      !getInput("maximum_offset", maximum) || !std::isfinite(maximum) ||
      maximum <= 0. || maximum > .10 || path.poses.empty() ||
      goal.header.frame_id != path.header.frame_id) {return BT::NodeStatus::FAILURE;}
    const auto end = path.poses.back();
    const double dx = goal.pose.position.x - end.pose.position.x;
    const double dy = goal.pose.position.y - end.pose.position.y;
    const double distance = std::hypot(dx, dy);
    if (!std::isfinite(distance) || distance > maximum) {return BT::NodeStatus::FAILURE;}
    // A near goal can cause a lattice manoeuvre that passes through its
    // own endpoint, leaves the area, and then comes back to align yaw.
    // Reject the loop rather than trimming through unchecked space.
    const auto distance_to_goal = [&](const auto & pose) {
        const auto & p = pose.pose.position;
        return std::hypot(p.x - goal.pose.position.x, p.y - goal.pose.position.y);
      };
    // A two-leg route can also pass the goal on its first leg when
    // starting farther away. Don't reject real detours before that point.
    bool passed = false;
    for (const auto & pose : path.poses) {
      const double d = distance_to_goal(pose);
      if (!std::isfinite(d) || (passed && d > .40)) {return BT::NodeStatus::FAILURE;}
      passed = passed || d <= .10;
    }
    connection.header = path.header;
    connection.poses.push_back(end);
    const int steps = static_cast<int>(std::ceil(distance / .01));
    for (int i = 1; i <= steps; ++i) {
      auto pose = end;
      pose.pose.position.x += dx * i / steps;
      pose.pose.position.y += dy * i / steps;
      path.poses.push_back(pose);
      connection.poses.push_back(pose);
    }
    setOutput("path", path);
    setOutput("connection", connection);
    return BT::NodeStatus::SUCCESS;
  }
};

inline double planningTime()
{
  return std::chrono::duration<double>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A confirmed obstacle may cover the goal even when its centre cell is
// free. Avoid repeatedly launching two-leg arrival manoeuvres when no
// orientation fits. This veto cannot authorize a path or clear a map.
class GoalAreaAvailable : public BT::StatefulActionNode
{
  using Grid = nav_msgs::msg::OccupancyGrid;
  using Pose = geometry_msgs::msg::PoseStamped;
  struct Evidence
  {
    rclcpp::CallbackGroup::SharedPtr group;
    rclcpp::Subscription<Grid>::SharedPtr sub;
    Grid grid;
    Pose blocked_goal;
    double received = -1.;
  };

public:
  GoalAreaAvailable(const std::string & name, const BT::NodeConfiguration & config)
  : BT::StatefulActionNode(name, config),
    logger_(config.blackboard->get<rclcpp::Node::SharedPtr>("node")->get_logger())
  {
    auto board = config.blackboard;
    if (!board->get("go2_goal_evidence", evidence_)) {
      auto node = board->get<rclcpp::Node::SharedPtr>("node");
      evidence_ = std::make_shared<Evidence>();
      // Poll the latest complete memory grid from the BT thread. Do not
      // compete with the navigator executor for subscription callbacks.
      evidence_->group = node->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive, false);
      rclcpp::SubscriptionOptions opts;
      opts.callback_group = evidence_->group;
      evidence_->sub = node->create_subscription<Grid>(
        "/safety/navigation_global", rclcpp::QoS(1).transient_local(),
        [](Grid::ConstSharedPtr) {}, opts);
      board->set("go2_goal_evidence", evidence_);
    }
  }

  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<Pose>("goal"), BT::InputPort<double>("length"),
      BT::InputPort<double>("width"), BT::InputPort<double>("offset"),
      BT::InputPort<bool>("check_heading", false, "Check one proposed final footprint"),
      BT::InputPort<nav_msgs::msg::Path>("arrival_path"),
      BT::InputPort<bool>("wait_if_blocked", false, "Wait for confirmed clearance"),
      BT::InputPort<Pose>("reserve_for", "Original click with a dedicated clearance budget")};
  }

  BT::NodeStatus onStart() override
  {
    reserve_ = config().input_ports.count("reserve_for") != 0;
    if (reserve_) {
      Pose request;
      if (!getInput("reserve_for", request) || request.header.frame_id.empty()) {
        return BT::NodeStatus::FAILURE;
      }
      // The anchored pose loses its timestamp. Key the extra wait to the
      // original request so replanning cannot repeatedly renew the budget.
      if (request != request_) {
        request_ = request;
        remaining_ = 4.;
      }
    }
    deadline_ = planningTime() + (reserve_ ? remaining_ : 1.);
    return evaluate();
  }

  BT::NodeStatus onRunning() override {return evaluate();}
  void onHalted() override {}

private:
  BT::NodeStatus evaluate()
  {
    Pose goal;
    bool wake = false;
    double length, width, offset;
    if (!getInput("goal", goal) || goal.header.frame_id.empty() ||
      !getInput("length", length) || !getInput("width", width) ||
      !getInput("offset", offset) || !getInput("wait_if_blocked", wake))
    {return BT::NodeStatus::FAILURE;}
    bool check_heading = false;
    getInput("check_heading", check_heading);
    if (config().input_ports.count("arrival_path")) {
      nav_msgs::msg::Path path;
      if (!check_heading || !getInput("arrival_path", path) || path.poses.empty() ||
        path.header.frame_id != goal.header.frame_id) {return BT::NodeStatus::FAILURE;}
      goal.pose = path.poses.back().pose;
    }
    auto & e = *evidence_;
    if (wake && e.blocked_goal != goal) {return BT::NodeStatus::FAILURE;}
    rclcpp::MessageInfo info;
    const double now = planningTime();
    if (e.sub->take(e.grid, info)) {e.received = now;}
    const bool fresh = e.received >= 0. && now - e.received <= .75 &&
      e.grid.header.frame_id == goal.header.frame_id;
    if (check_heading) {
      // A post wholly inside the final rectangle can miss a perimeter
      // check. A veto here rejects this candidate alone, never the click.
      // Missing evidence cannot approve travel: Nav2 still validates it.
      return fresh && blocked(e.grid, goal, length, width, 0., true) ?
             BT::NodeStatus::FAILURE : BT::NodeStatus::SUCCESS;
    }
    // Handle this wait locally. Cancelling Nav2's asynchronous Wait action
    // on an early clearance can stall the BT waiting for its action result.
    if (reserve_) {
      remaining_ = std::max(0., deadline_ - now);
      // Return control to the ordinary bounded recovery on timeout.
      // Only a fresh grid can wake this retry early.
      if (remaining_ <= 0.) {return BT::NodeStatus::FAILURE;}
    }
    if (wake && now >= deadline_) {return BT::NodeStatus::SUCCESS;}
    if (fresh && blocked(e.grid, goal, length, width, offset)) {
      // The desktop reads this node's /rosout message during bounded
      // retries. Refresh it once per attempt, not on every waiting tick.
      if (!wake) {
        RCLCPP_WARN(logger_,
          "Goal area blocked: no free body orientation at (%.3f, %.3f) in confirmed grid",
          goal.pose.position.x, goal.pose.position.y);
      }
      e.blocked_goal = goal;
      return wake ? BT::NodeStatus::RUNNING : BT::NodeStatus::FAILURE;
    }
    if (wake && !fresh) {return BT::NodeStatus::RUNNING;}
    e.blocked_goal = Pose{};
    return BT::NodeStatus::SUCCESS;
  }

  static bool blocked(const Grid & grid, const Pose & goal, double l, double w, double offset,
    bool check_heading = false)
  {
    const auto & m = grid.info;
    const auto & o = m.origin.position;
    const auto & q = m.origin.orientation;
    const auto & p = goal.pose.position;
    const double r = m.resolution;
    if (!(r >= .01 && r <= .2 && l > 0. && w > 0. && offset >= 0.) ||
      !std::isfinite(p.x + p.y + o.x + o.y + l + w + offset) ||
      q.x != 0. || q.y != 0. || q.z != 0. || q.w != 1. ||
      grid.data.size() != static_cast<size_t>(m.width) * m.height) {return false;}
    const double x = (p.x - o.x) / r, y = (p.y - o.y) / r;
    if (!(x >= 0. && x < m.width && y >= 0. && y < m.height)) {return false;}
    // Shrink each tested rectangle by the maximum possible endpoint
    // shift, within-cell error and corner travel between heading samples.
    // Each witness cell then rules out an entire interval, not just its centre.
    constexpr int bins = 72;
    const double radius = std::hypot(l, w);
    const double step = std::acos(-1.) / bins;
    const double margin = offset + r * std::sqrt(.5) + radius * step * .5;
    if (margin >= std::min(l, w)) {return false;}
    const int n = static_cast<int>(std::ceil(radius / r));
    std::vector<std::pair<double, double>> hits;
    for (int j = std::max(0, int(y) - n); j <= std::min(int(m.height)-1, int(y)+n); ++j) {
      for (int i = std::max(0, int(x) - n); i <= std::min(int(m.width)-1, int(x)+n); ++i) {
        if (grid.data[size_t(j) * m.width + i] == 100) {
          hits.emplace_back((i + .5 - x) * r, (j + .5 - y) * r);
        }
      }
    }
    if (check_heading) {
      tf2::Quaternion rotation;
      tf2::fromMsg(goal.pose.orientation, rotation);
      if (!std::isfinite(rotation.length2()) || std::abs(rotation.length2() - 1.) > .001) {
        return true;
      }
      const auto forward = tf2::quatRotate(rotation, tf2::Vector3(1., 0., 0.));
      const double c = forward.x(), s = forward.y();
      return std::any_of(hits.begin(), hits.end(), [&](const auto & h) {
          return std::abs(c*h.first + s*h.second) <= l &&
                 std::abs(c*h.second - s*h.first) <= w;
        });
    }
    for (int i = 0; i < bins; ++i) {
      const double c = std::cos(step*i), s = std::sin(step*i);
      if (std::none_of(hits.begin(), hits.end(), [&](const auto & h) {
          return std::abs(c*h.first + s*h.second) < l - margin &&
                 std::abs(c*h.second - s*h.first) < w - margin;
        })) {return false;}
    }
    return true;
  }
  rclcpp::Logger logger_;
  double deadline_ = 0.;
  Pose request_;
  bool reserve_ = false;
  double remaining_ = 0.;
  std::shared_ptr<Evidence> evidence_;
};

// Commit a successful candidate and its requested goal together. Nav2 clears
// its path output on an aborted/cancelled planner action; that intermediate
// output must not replace the path currently being followed.
class RememberPlanningGoal : public BT::SyncActionNode
{
public:
  using BT::SyncActionNode::SyncActionNode;
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<geometry_msgs::msg::PoseStamped>("goal"),
      BT::InputPort<nav_msgs::msg::Path>("candidate"),
      BT::OutputPort<nav_msgs::msg::Path>("path"),
      BT::OutputPort<geometry_msgs::msg::PoseStamped>("planned_goal"),
      BT::OutputPort<double>("planned_at")};
  }
  BT::NodeStatus tick() override
  {
    geometry_msgs::msg::PoseStamped goal;
    nav_msgs::msg::Path candidate;
    if (!getInput("goal", goal) || !getInput("candidate", candidate) ||
      candidate.poses.empty() || candidate.header.frame_id != goal.header.frame_id)
    {return BT::NodeStatus::FAILURE;}
    setOutput("path", candidate);
    setOutput("planned_goal", goal);
    setOutput("planned_at", planningTime());
    return BT::NodeStatus::SUCCESS;
  }
};

// Recovery remains RUNNING until the upstream planning branch has committed
// a route for the current goal. This prevents a synchronous recovery retry
// from immediately sending the same cached route back to the controller.
class InvalidatePlanningGoal : public BT::StatefulActionNode
{
public:
  using BT::StatefulActionNode::StatefulActionNode;
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<geometry_msgs::msg::PoseStamped>("goal"),
      BT::BidirectionalPort<geometry_msgs::msg::PoseStamped>("planned_goal")};
  }
  BT::NodeStatus onStart() override
  {
    setOutput("planned_goal",geometry_msgs::msg::PoseStamped{});
    return BT::NodeStatus::RUNNING;
  }
  BT::NodeStatus onRunning() override
  {
    geometry_msgs::msg::PoseStamped goal, planned;
    return getInput("goal",goal) && getInput("planned_goal",planned) &&
      !goal.header.frame_id.empty() && goal == planned ?
      BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
  }
  void onHalted() override {}
};

class CanReusePath : public BT::SyncActionNode
{
public:
  using BT::SyncActionNode::SyncActionNode;
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<nav_msgs::msg::Path>("path"),
      BT::InputPort<geometry_msgs::msg::PoseStamped>("goal"),
      BT::InputPort<geometry_msgs::msg::PoseStamped>("planned_goal"),
      BT::InputPort<double>("planned_at"),
      BT::InputPort<double>("endpoint_tolerance", 1.e-4, "Planner endpoint quantization only"),
      BT::InputPort<double>("staging_retry", 2.0, "Retry the occupied final goal after this interval")};
  }
  BT::NodeStatus tick() override
  {
    nav_msgs::msg::Path path;
    geometry_msgs::msg::PoseStamped goal, planned;
    double planned_at = 0., retry = 0.;
    if (!getInput("path", path) || path.poses.empty() || !getInput("goal", goal) ||
      !getInput("planned_goal", planned) || goal != planned ||
      path.header.frame_id != goal.header.frame_id || !getInput("planned_at", planned_at))
    {
      return BT::NodeStatus::FAILURE;
    }
    const auto & end = path.poses.back().pose.position;
    double tolerance=0.;
    if (!getInput("endpoint_tolerance",tolerance) || !std::isfinite(tolerance) ||
      tolerance<0. || tolerance>.10) {return BT::NodeStatus::FAILURE;}
    if (std::hypot(end.x-goal.pose.position.x, end.y-goal.pose.position.y) <= tolerance) {
      return BT::NodeStatus::SUCCESS;
    }
    getInput("staging_retry", retry);
    const double age = planningTime() - planned_at;
    return std::isfinite(age) && age >= 0. && age < retry ?
           BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }
};

class PathEndsAtGoal : public BT::SyncActionNode
{
public:
  using BT::SyncActionNode::SyncActionNode;

  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<nav_msgs::msg::Path>("path"),
      BT::InputPort<geometry_msgs::msg::PoseStamped>("goal"),
      BT::InputPort<double>("endpoint_tolerance", 1.e-4, "Planner endpoint quantization only")};
  }

  BT::NodeStatus tick() override
  {
    geometry_msgs::msg::PoseStamped goal;
    nav_msgs::msg::Path path;
    if (!getInput("goal", goal) || !getInput("path", path) || path.poses.empty() ||
      path.header.frame_id != goal.header.frame_id)
    {
      return BT::NodeStatus::FAILURE;
    }
    const auto & end = path.poses.back().pose.position;
    const auto & target = goal.pose.position;
    double tolerance=0.;
    if (!getInput("endpoint_tolerance",tolerance) || !std::isfinite(tolerance) ||
      tolerance<0. || tolerance>.10) {return BT::NodeStatus::FAILURE;}
    return std::hypot(end.x - target.x, end.y - target.y) <= tolerance ?
           BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }
};

}  // namespace go2_navigation

BT_REGISTER_NODES(factory)
{
  factory.registerNodeType<go2_navigation::GoalAreaAvailable>("GoalAreaAvailable");
  factory.registerNodeType<go2_navigation::ShortArrivalPath>("ShortArrivalPath");
  factory.registerNodeType<go2_navigation::RetryArrivalHeading>("RetryArrivalHeading");
  factory.registerNodeType<go2_navigation::ConnectLatticeGoal>("ConnectLatticeGoal");
  factory.registerNodeType<go2_navigation::LatestGoalPose>("LatestGoalPose");
  factory.registerNodeType<go2_navigation::PathEndsAtGoal>("PathEndsAtGoal");
  factory.registerNodeType<go2_navigation::RememberPlanningGoal>("RememberPlanningGoal");
  factory.registerNodeType<go2_navigation::CanReusePath>("CanReusePath");
  factory.registerNodeType<go2_navigation::InvalidatePlanningGoal>("InvalidatePlanningGoal");
}
