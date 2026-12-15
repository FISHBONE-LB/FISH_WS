// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "nav2_core/exceptions.hpp"
#include "nav2_smac_planner/smac_planner_2d.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace go2_navigation
{

// Humble Smac2D ends at a grid-cell centre, including returning the start pose
// when both poses share a cell. At 8 cm resolution that can exceed a 5 cm goal
// radius. Keep its checked route and finish at the requested point in that
// same checked goal cell; never substitute a neighbouring tolerated cell.
class ExactGoalSmac2D : public nav2_smac_planner::SmacPlanner2D
{
public:
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override
  {
    costmap_ros_ = costmap;
    SmacPlanner2D::configure(parent, name, tf, costmap);
    nav2_util::declare_parameter_if_not_declared(
      parent.lock(), name + ".path_switch_cost_margin", rclcpp::ParameterValue(0.18));
    nav2_util::declare_parameter_if_not_declared(
      parent.lock(), name + ".stage_at_occupied_goal", rclcpp::ParameterValue(false));
    nav2_util::declare_parameter_if_not_declared(
      parent.lock(), name + ".preferred_clearance", rclcpp::ParameterValue(0.0));
    nav2_util::declare_parameter_if_not_declared(
      parent.lock(),name+".direct_path_max_cost",rclcpp::ParameterValue(20));
    nav2_util::declare_parameter_if_not_declared(
      parent.lock(),name+".shortcut_max_cost",rclcpp::ParameterValue(0));
    stage_at_occupied_goal_ = parent.lock()->get_parameter(name + ".stage_at_occupied_goal").as_bool();
  }

  void deactivate() override
  {
    SmacPlanner2D::deactivate();
    std::scoped_lock lock(route_mutex_);
    previous_plan_.poses.clear();
    blocked_goal_.reset();
    waiting_pose_.reset();
  }

  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal) override
  {
    std::scoped_lock route_lock(route_mutex_);
    if (!stage_at_occupied_goal_) {return create_exact_plan(start, goal);}
    for (const auto & waiting : waiting_poses(start, goal)) {
      if (distance(start.pose.position, waiting.pose.position) <= 0.10) {
        waiting_pose_ = waiting;
        return nav_msgs::msg::Path();
      }
      try {
        auto path = create_exact_plan(start, waiting);
        if (!path.poses.empty()) {
          waiting_pose_ = waiting;
          return path;
        }
      } catch (const nav2_core::PlannerException &) {
        // The other side may have a reachable, unoccupied waiting pose.
      }
    }
    return nav_msgs::msg::Path();
  }

private:
  nav_msgs::msg::Path create_exact_plan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal)
  {
    const auto node = _node.lock();
    const double switch_margin = node->get_parameter(_name + ".path_switch_cost_margin").as_double();
    const double travel_weight = node->get_parameter(_name + ".cost_travel_multiplier").as_double();
    const bool allow_unknown = node->get_parameter(_name + ".allow_unknown").as_bool();
    const double clearance = node->get_parameter(_name + ".preferred_clearance").as_double();
    const auto direct_cost=node->get_parameter(_name+".direct_path_max_cost").as_int();
    const auto shortcut_cost=node->get_parameter(_name+".shortcut_max_cost").as_int();
    if (direct_cost<0 || direct_cost>80 || shortcut_cost<0 || shortcut_cost>80) {
      throw nav2_core::PlannerException("Invalid safe route cost band");
    }
    auto * map = costmap_ros_->getCostmap();
    const auto & origin = start.pose.position;
    // Check the cheap known-free route before running A*. Recheck the live
    // grid on EVERY request, including endpoint and diagonal corner cells.
    // Unknown or inflated space always falls back to the regular planner.
    if (std::isfinite(clearance) && clearance > 0.0 &&
      start.header.frame_id == costmap_ros_->getGlobalFrameID() &&
      goal.header.frame_id == start.header.frame_id &&
      std::isfinite(origin.x) && std::isfinite(origin.y) &&
      std::isfinite(goal.pose.position.x) && std::isfinite(goal.pose.position.y))
    {
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
      const std::vector<geometry_msgs::msg::PoseStamped> target{goal};
      if (std::isfinite(route_cost(*map, origin, target.begin(), target.end(), false, 0.0,direct_cost))) {
        nav_msgs::msg::Path direct;
        direct.header.frame_id = start.header.frame_id;
        direct.header.stamp = node->now();
        auto point = start;
        point.header = direct.header;
        const int steps = std::max(1, static_cast<int>(
            std::ceil(distance(origin, goal.pose.position) / map->getResolution())));
        direct.poses.reserve(steps + 1);
        for (int i = 0; i < steps; ++i) {
          const double fraction = static_cast<double>(i) / steps;
          point.pose.position.x = origin.x + fraction * (goal.pose.position.x - origin.x);
          point.pose.position.y = origin.y + fraction * (goal.pose.position.y - origin.y);
          direct.poses.push_back(point);
        }
        auto exact = goal;
        exact.header = direct.header;
        direct.poses.push_back(exact);
        orient_path(direct.poses);
        previous_plan_ = direct;
        return direct;
      }
    }
    auto path = SmacPlanner2D::createPlan(start, goal);
    if (path.poses.empty()) {
      previous_plan_.poses.clear();
      return path;
    }
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
    unsigned int gx, gy, ex, ey;
    const auto & end = path.poses.back().pose.position;
    if (!map->worldToMap(goal.pose.position.x, goal.pose.position.y, gx, gy) ||
      !map->worldToMap(end.x, end.y, ex, ey) || gx != ex || gy != ey)
    {
      previous_plan_.poses.clear();
      path.poses.clear();
      return path;
    }
    const auto cost = map->getCost(gx, gy);
    if (blocked(cost, allow_unknown)) {
      previous_plan_.poses.clear();
      path.poses.clear();
      return path;
    }
    auto exact = goal;
    exact.header = path.header;
    path.poses.push_back(exact);
    if (std::isfinite(clearance) && clearance > 0.0) {
      widen_path(*map, origin, path, clearance, allow_unknown);
      simplify_path(*map,path,travel_weight,shortcut_cost);
    }

    if (switch_margin > 0.0 && previous_plan_.header.frame_id == path.header.frame_id &&
      !previous_plan_.poses.empty() && previous_plan_.poses.back().pose == goal.pose)
    {
      auto nearest = std::min_element(previous_plan_.poses.begin(), previous_plan_.poses.end(),
          [&origin](const auto & a, const auto & b) {
            return distance(origin, a.pose.position) < distance(origin, b.pose.position);
          });
      if (distance(origin, nearest->pose.position) <= 3.0 * map->getResolution()) {
        // Score the remaining route and its connector on the same live grid.
        // Any newly blocked cell invalidates it, regardless of the margin.
        const auto old_cost = route_cost(*map, origin, nearest, previous_plan_.poses.end(),
            allow_unknown, travel_weight);
        const auto new_cost = route_cost(*map, origin, path.poses.begin(), path.poses.end(),
            allow_unknown, travel_weight);
        if (std::isfinite(old_cost) && old_cost <= new_cost + switch_margin &&
          route_cost(*map,origin,nearest,previous_plan_.poses.end(),allow_unknown,0.) <=
          route_cost(*map,origin,path.poses.begin(),path.poses.end(),allow_unknown,0.)+.03 &&
          heading_change(nearest,previous_plan_.poses.end()) <=
          heading_change(path.poses.begin(),path.poses.end()) + .15) {
          path.poses.assign(nearest, previous_plan_.poses.end());
          if (distance(origin, path.poses.front().pose.position) > 1.e-6) {
            path.poses.insert(path.poses.begin(), start);
          }
          for (auto & pose : path.poses) {pose.header = path.header;}
        }
      }
    }
    // Cache the route actually delivered to the controller. Reusing an
    // unwidened centreline and widening it again moves the tracking target
    // between replans even when the selected side has not changed.
    previous_plan_ = path;
    return path;
  }

  struct ObstacleDistance
  {
    double x{}, y{}, distance{};
  };

  // Bounded visibility shortcuts remove repeated small bends without moving
  // into a higher-cost band or crossing an unknown/occupied diagonal corner.
  static void simplify_path(const nav2_costmap_2d::Costmap2D & map,
    nav_msgs::msg::Path & path,double weight,unsigned char safe_band)
  {
    const auto original=path.poses;
    if (original.size()<3) {return;}
    std::vector<double> length(original.size(),0.),cost(original.size(),0.);
    for (std::size_t i=1;i<original.size();++i) {
      length[i]=length[i-1]+distance(original[i-1].pose.position,original[i].pose.position);
      cost[i]=cost[i-1]+route_cost(map,original[i-1].pose.position,
        original.begin()+i,original.begin()+i+1,false,weight,252);
    }
    // Unknown-space planning remains unchanged; it is never shortcut evidence.
    if (!std::isfinite(cost.back())) {return;}
    std::vector<geometry_msgs::msg::PoseStamped> result{original.front()};
    for (std::size_t i=0;i+1<original.size();) {
      std::size_t end=i+1;
      while (end+1<original.size() && length[end+1]-length[i]<=4.0) {++end;}
      unsigned char peak=0;
      std::vector<unsigned char> peaks(end-i+1,0);
      for (std::size_t j=i;j<=end;++j) {
        unsigned int x,y;
        if (!map.worldToMap(original[j].pose.position.x,original[j].pose.position.y,x,y)) {return;}
        peak=std::max(peak,map.getCost(x,y));peaks[j-i]=peak;
      }
      std::size_t chosen=i+1;
      const std::size_t stride=std::max<std::size_t>(1,(end-i+23)/24);
      for (std::size_t j=end;j>i+1;) {
        const auto shortcut=route_cost(map,original[i].pose.position,
          original.begin()+j,original.begin()+j+1,false,weight,std::max(safe_band,peaks[j-i]));
        const bool safe_shorter=safe_band>0 && std::isfinite(route_cost(map,
          original[i].pose.position,original.begin()+j,original.begin()+j+1,false,0.,safe_band));
        if (std::isfinite(shortcut) && (safe_shorter || shortcut<=cost[j]-cost[i]+1.e-6)) {
          chosen=j;break;
        }
        if (j<=i+1+stride) {break;}
        j-=stride;
      }
      const auto & a=original[i].pose.position;
      const auto & b=original[chosen].pose.position;
      const int steps=std::max(1,static_cast<int>(std::ceil(distance(a,b)/map.getResolution())));
      for (int k=1;k<steps;++k) {
        auto p=original[i];const double t=static_cast<double>(k)/steps;
        p.pose.position.x=a.x+t*(b.x-a.x);p.pose.position.y=a.y+t*(b.y-a.y);
        result.push_back(p);
      }
      result.push_back(original[chosen]);i=chosen;
    }
    orient_path(result);path.poses=std::move(result);
  }

  template<class Iterator>
  static double heading_change(Iterator first,Iterator end)
  {
    if (first==end) {return 0.;}
    auto previous=first++;double total=0.,heading=0.;bool have_heading=false;
    for (;first!=end;previous=first++) {
      const auto & a=previous->pose.position;const auto & b=first->pose.position;
      if (distance(a,b)<1.e-6) {continue;}
      const double next=std::atan2(b.y-a.y,b.x-a.x);
      if (have_heading) {total+=std::abs(std::remainder(next-heading,2.*M_PI));}
      heading=next;have_heading=true;
    }
    return total;
  }

  static ObstacleDistance nearest_obstacle(
    const nav2_costmap_2d::Costmap2D & map, const geometry_msgs::msg::Point & p, double radius)
  {
    ObstacleDistance nearest{0., 0., radius};
    unsigned int mx, my;
    if (!map.worldToMap(p.x, p.y, mx, my)) {return nearest;}
    const int cells = static_cast<int>(std::ceil(radius / map.getResolution()));
    const int x = static_cast<int>(mx), y = static_cast<int>(my);
    const int end_x = std::min(static_cast<int>(map.getSizeInCellsX()) - 1, x + cells);
    const int end_y = std::min(static_cast<int>(map.getSizeInCellsY()) - 1, y + cells);
    double best_sq = radius * radius;
    for (int iy = std::max(0, y - cells); iy <= end_y; ++iy) {
      for (int ix = std::max(0, x - cells); ix <= end_x; ++ix) {
        if (map.getCost(ix, iy) != nav2_costmap_2d::LETHAL_OBSTACLE) {continue;}
        double world_x, world_y;
        map.mapToWorld(ix, iy, world_x, world_y);
        const double dx = p.x - world_x, dy = p.y - world_y;
        const double squared = dx * dx + dy * dy;
        if (squared < best_sq) {
          best_sq = squared;
          nearest.x = dx;
          nearest.y = dy;
        }
      }
    }
    nearest.distance = std::sqrt(best_sq);
    return nearest;
  }

  static void widen_path(
    const nav2_costmap_2d::Costmap2D & map, const geometry_msgs::msg::Point & start,
    nav_msgs::msg::Path & path, double clearance, bool allow_unknown)
  {
    if (path.poses.size() < 3) {return;}
    std::vector<double> lengths(path.poses.size(), 0.0);
    for (std::size_t i = 1; i < path.poses.size(); ++i) {
      lengths[i] = lengths[i - 1] +
        distance(path.poses[i - 1].pose.position, path.poses[i].pose.position);
    }
    auto wider = path.poses;
    bool changed = false;
    for (std::size_t i = 1; i + 1 < path.poses.size(); ++i) {
      auto & p = wider[i].pose.position;
      unsigned int x, y;
      if (!map.worldToMap(p.x, p.y, x, y) || blocked(map.getCost(x, y), false)) {continue;}
      const auto near = nearest_obstacle(map, p, clearance);
      if (near.distance <= 1.e-6 || near.distance >= clearance) {continue;}
      // Taper the lateral preference at the original start and exact goal.
      const double taper = std::min(1.0, std::min(lengths[i], lengths.back() - lengths[i]) / .45);
      const double offset = taper * std::min(0.14, clearance - near.distance);
      auto candidate = p;
      candidate.x += offset * near.x / near.distance;
      candidate.y += offset * near.y / near.distance;
      if (offset >= 0.005 && map.worldToMap(candidate.x, candidate.y, x, y) &&
        !blocked(map.getCost(x, y), false) &&
        nearest_obstacle(map, candidate, clearance).distance > near.distance + .004)
      {
        p = candidate;
        changed = true;
      }
    }
    if (!changed) {return;}
    auto smoothed = path.poses;
    for (std::size_t i = 1; i + 1 < path.poses.size(); ++i) {
      auto candidate = path.poses[i].pose.position;
      double dx = 0., dy = 0., weight_sum = 0.;
      for (std::size_t j = (i > 3 ? i - 3 : 0); j < std::min(i + 4, wider.size()); ++j) {
        const double weight = 4.0 - std::abs(static_cast<double>(j) - static_cast<double>(i));
        dx += weight * (wider[j].pose.position.x - path.poses[j].pose.position.x);
        dy += weight * (wider[j].pose.position.y - path.poses[j].pose.position.y);
        weight_sum += weight;
      }
      candidate.x += dx / weight_sum;
      candidate.y += dy / weight_sum;
      unsigned int x, y;
      if (map.worldToMap(candidate.x, candidate.y, x, y) &&
        !blocked(map.getCost(x, y), false) &&
        nearest_obstacle(map, candidate, clearance).distance >=
        nearest_obstacle(map, path.poses[i].pose.position, clearance).distance)
      {
        smoothed[i].pose.position = candidate;
      }
    }
    if (std::isfinite(route_cost(map, start, smoothed.begin(), smoothed.end(), allow_unknown, 0.0))) {
      orient_path(smoothed);
      path.poses = std::move(smoothed);
    }
  }

  static void orient_path(std::vector<geometry_msgs::msg::PoseStamped> & poses)
  {
    for (std::size_t i = 0; i + 1 < poses.size(); ++i) {
      const auto & a = poses[i].pose.position;
      const auto & b = poses[i + 1].pose.position;
      if (distance(a, b) <= 1.e-6) {continue;}
      const double yaw = std::atan2(b.y - a.y, b.x - a.x);
      auto & orientation = poses[i].pose.orientation;
      orientation.x = orientation.y = 0.0;
      orientation.z = std::sin(0.5 * yaw);
      orientation.w = std::cos(0.5 * yaw);
    }
  }

  std::vector<geometry_msgs::msg::PoseStamped> waiting_poses(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal)
  {
    if (!blocked_goal_ || blocked_goal_->header.frame_id != goal.header.frame_id ||
      blocked_goal_->pose != goal.pose)
    {
      blocked_goal_ = goal;
      waiting_pose_.reset();
      previous_plan_.poses.clear();
    }
    auto & map = *costmap_ros_->getCostmap();
    std::scoped_lock lock(*map.getMutex());
    const auto & target = goal.pose.position;
    const auto & robot = start.pose.position;
    unsigned int gx, gy, sx, sy;
    if (!map.worldToMap(target.x, target.y, gx, gy) ||
      !map.worldToMap(robot.x, robot.y, sx, sy) ||
      !blocked(map.getCost(gx, gy), true) || blocked(map.getCost(sx, sy), true))
    {
      return {};
    }
    const auto available = [&map](const auto & waiting) {
        unsigned int x, y;
        const auto & p = waiting.pose.position;
        return map.worldToMap(p.x, p.y, x, y) && map.getCost(x, y) <= 80;
      };
    std::vector<geometry_msgs::msg::PoseStamped> poses;
    if (waiting_pose_ && available(*waiting_pose_)) {poses.push_back(*waiting_pose_);}
    const double heading = std::atan2(target.y - robot.y, target.x - robot.x);
    std::vector<geometry_msgs::msg::PoseStamped> sides;
    for (const double side : {-1.0, 1.0}) {
      for (const double angle : {1.57, 2.10}) {
        auto candidate = goal;
        candidate.pose.position.x += 0.72 * std::cos(heading + side * angle);
        candidate.pose.position.y += 0.72 * std::sin(heading + side * angle);
        if (available(candidate) &&
          (!waiting_pose_ || distance(candidate.pose.position, waiting_pose_->pose.position) > 0.05))
        {
          sides.push_back(candidate);
        }
      }
    }
    std::stable_sort(sides.begin(), sides.end(), [&robot](const auto & a, const auto & b) {
      return distance(robot, a.pose.position) < distance(robot, b.pose.position);
    });
    poses.insert(poses.end(), sides.begin(), sides.end());
    return poses;
  }

  using PoseIterator = std::vector<geometry_msgs::msg::PoseStamped>::const_iterator;

  static double distance(const geometry_msgs::msg::Point & a, const geometry_msgs::msg::Point & b)
  {
    return std::hypot(a.x - b.x, a.y - b.y);
  }

  static bool blocked(unsigned char cost, bool allow_unknown)
  {
    return cost == nav2_costmap_2d::NO_INFORMATION ? !allow_unknown :
           cost >= nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
  }

  static double route_cost(
    const nav2_costmap_2d::Costmap2D & map, geometry_msgs::msg::Point from,
    PoseIterator first, PoseIterator end, bool allow_unknown, double travel_weight,
    unsigned char max_cost = nav2_costmap_2d::NO_INFORMATION)
  {
    double score = 0.0;
    for (; first != end; ++first) {
      const auto & to = first->pose.position;
      const double length = distance(from, to);
      const int steps = std::max(1, static_cast<int>(std::ceil(2.0 * length / map.getResolution())));
      const bool check_corners = max_cost < nav2_costmap_2d::NO_INFORMATION;
      unsigned int previous_x = 0, previous_y = 0;
      if (check_corners && (!map.worldToMap(from.x, from.y, previous_x, previous_y) ||
        map.getCost(previous_x, previous_y) > max_cost))
      {
        return std::numeric_limits<double>::infinity();
      }
      for (int i = 1; i <= steps; ++i) {
        const double t = static_cast<double>(i) / steps;
        unsigned int x, y;
        if (!map.worldToMap(from.x + t * (to.x - from.x), from.y + t * (to.y - from.y), x, y)) {
          return std::numeric_limits<double>::infinity();
        }
        const auto cost = map.getCost(x, y);
        if (cost > max_cost || blocked(cost, allow_unknown)) {
          return std::numeric_limits<double>::infinity();
        }
        if (check_corners && x != previous_x && y != previous_y &&
          (map.getCost(x, previous_y) > max_cost || map.getCost(previous_x, y) > max_cost))
        {
          return std::numeric_limits<double>::infinity();
        }
        previous_x = x;
        previous_y = y;
        const double penalty = cost == nav2_costmap_2d::NO_INFORMATION ? 0.0 :
          static_cast<double>(cost) / (nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE - 1);
        score += length / steps * (1.0 + travel_weight * penalty);
      }
      from = to;
    }
    return score;
  }

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  std::mutex route_mutex_;
  nav_msgs::msg::Path previous_plan_;
  bool stage_at_occupied_goal_{false};
  std::optional<geometry_msgs::msg::PoseStamped> blocked_goal_;
  std::optional<geometry_msgs::msg::PoseStamped> waiting_pose_;
};

}  // namespace go2_navigation

PLUGINLIB_EXPORT_CLASS(go2_navigation::ExactGoalSmac2D, nav2_core::GlobalPlanner)
