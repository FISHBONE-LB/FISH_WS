// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__EXECUTION_SAFETY_HPP_
#define GO2_NAVIGATION__EXECUTION_SAFETY_HPP_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "go2_navigation/motion_geometry.hpp"
#include "nav2_util/node_utils.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

namespace go2_navigation
{
// Use the same physical rectangle and constant-curvature arc as the final gate.
// Exact measured/remembered endpoints avoid adding a second costmap-cell radius.
inline double execution_arc_contact_time(
  const std::vector<ObstaclePoint> & points, double vx, double vy, double wz,
  double half_length, double half_width, double horizon, double center_x = 0.0,
  bool ignore_initial_overlap = false)
{
  const double speed = std::hypot(vx, vy);
  const double radius = std::hypot(half_length + std::abs(center_x), half_width) +
    speed * horizon;
  std::vector<const ObstaclePoint *> nearby;
  for (const auto & p : points) {
    if (ignore_initial_overlap && std::abs(p.x - center_x) <= half_length &&
      std::abs(p.y) <= half_width) {continue;}
    if (p.x * p.x + p.y * p.y <= radius * radius) {nearby.push_back(&p);}
  }
  if (nearby.empty()) {return std::numeric_limits<double>::infinity();}
  const int steps = std::max({1, static_cast<int>(std::ceil(horizon / .04)),
      static_cast<int>(std::ceil(std::abs(wz) * horizon / .025)),
      static_cast<int>(std::ceil(speed * horizon / .02))});
  for (int i = 0; i <= steps; ++i) {
    const double t = horizon * i / steps;
    const double c = std::cos(wz * t), s = std::sin(wz * t);
    const double dx = std::abs(wz) < 1.e-6 ? vx * t : (vx * s + vy * (c - 1.)) / wz;
    const double dy = std::abs(wz) < 1.e-6 ? vy * t : (vx * (1. - c) + vy * s) / wz;
    for (const auto * p : nearby) {
      const double x = p->x - dx, y = p->y - dy;
      if (std::abs(c * x + s * y - center_x) <= half_length + 1.e-12 &&
        std::abs(-s * x + c * y) <= half_width + 1.e-12) {return t;}
    }
  }
  return std::numeric_limits<double>::infinity();
}

inline bool execution_arc_clear(
  const std::vector<ObstaclePoint> & points, double vx, double vy, double wz,
  double half_length, double half_width, double horizon)
{
  return !std::isfinite(execution_arc_contact_time(
    points, vx, vy, wz, half_length, half_width, horizon));
}

// The reposition target has a radial position tolerance, not independent
// longitudinal and lateral errors. The disc containing every possible corner
// has radius hypot(length, width) + tolerance. Within that disc keep the
// conservative padded rectangle sweep. This never trims the physical body.
inline bool reposition_pivot_clear(
  const std::vector<ObstaclePoint> & points, double angle,
  double half_length, double half_width, double tolerance = .03)
{
  const double radius = std::hypot(half_length, half_width) + tolerance;
  std::vector<ObstaclePoint> nearby;
  for (const auto & p : points) {
    if (p.x * p.x + p.y * p.y <= radius * radius) {nearby.push_back(p);}
  }
  return execution_arc_clear(nearby, 0., 0., angle,
           half_length + tolerance, half_width + tolerance, 1.);
}

struct ExecutionContext
{
  bool enabled{false}, ready{false}, front_observed{false};
  double half_length{0.0}, half_width{0.0}, scan_age{0.0}, native_age{0.0};
  double response_time{.20}, approach_time{1.20}, minimum_translation{.22};
  double near_guard_start{0.0}, near_guard_end{0.0}, near_guard_half_width{0.0};
  std::vector<ObstaclePoint> raw, memory, native, points, observed_rays;

  geometry_msgs::msg::Twist::ConstSharedPtr rejected_gait;
  // A contact that just interrupted walking is a steering hint only. Keep
  // it out of points, braking, clearance, reverse visibility and the maps.
  std::vector<ObstaclePoint> interrupted_at;
  double interruption_weight{0.};

  bool recently_rejected(double vx, double vy, double wz) const
  {
    if (!rejected_gait || std::hypot(vx, vy) + std::abs(wz) < 1.e-6) {return false;}
    const auto & gait = *rejected_gait;
    const bool pivot = std::hypot(gait.linear.x, gait.linear.y) < .01;
    if (pivot != (std::hypot(vx, vy) < .01)) {return false;}
    if (pivot) {
      return wz * gait.angular.z > 0. && std::abs(wz) >= std::abs(gait.angular.z) - .12;
    }
    return std::hypot(vx - gait.linear.x, vy - gait.linear.y) <= .035 &&
           std::abs(wz - gait.angular.z) <= .12;
  }

  bool reverse_observed(double distance) const
  {
    return reverse_space_observed(observed_rays,half_length,half_width,distance) ||
      reverse_space_observed(raw,half_length,half_width,distance);
  }

  // Match scan_safety_gate's independent UnitreeNearGuard even if the
  // navigation footprint is shortened. Include its 1 cm measurement margin.
  double native_length() const {return std::max(.38, half_length) + .01;}
  double native_width() const {return std::max(.15, half_width) + .01;}

  bool native_clear(double vx, double vy, double wz, double duration, double extra = 0.) const
  {
    return execution_arc_clear(native, vx, vy, wz,
             native_length() + extra, native_width() + extra, duration);
  }

  bool pivot_clear(double angle, double tolerance = 0.) const
  {
    return std::isfinite(angle) &&
           execution_arc_clear(points,0.,0.,angle,half_length+tolerance,half_width+tolerance,1.) &&
           native_clear(0.,0.,angle,1.,tolerance) &&
           (near_guard_half_width <= 0. || !std::isfinite(execution_arc_contact_time(
             raw,0.,0.,angle,(near_guard_end-near_guard_start)*.5,
             near_guard_half_width,1.,(near_guard_start+near_guard_end)*.5,true)));
  }

  void discard_points_outside_command_horizon(double max_speed, double max_yaw)
  {
    const double braking = std::max(scan_age, native_age) + .25 + .5 * std::max(max_speed / .90, max_yaw / 1.50);
    const double horizon = std::max(braking, scan_age + response_time + approach_time);
    const double extent = std::max(std::hypot(native_length(), native_width()),
      std::hypot(std::max(std::abs(near_guard_start), std::abs(near_guard_end)),
      near_guard_half_width));
    const double radius = extent + max_speed * (horizon + .15) + 1.e-6;
    const auto outside = [radius](const ObstaclePoint & p) {
        return std::hypot(p.x, p.y) > radius;
      };
    for (auto * observations : {&raw, &memory, &native, &points}) {
      observations->erase(std::remove_if(observations->begin(), observations->end(), outside),
        observations->end());
    }
  }

  bool allows(double vx, double vy, double wz, double * gait_cost = nullptr) const
  {
    if (gait_cost) {*gait_cost = 0.;}
    if (!enabled) {return true;}
    if (!ready || !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(wz)) {
      return false;
    }
    const double speed = std::hypot(vx, vy);
    if (recently_rejected(vx, vy, wz)) {return false;}
    if (vx < -1.e-6 && !reverse_observed(.15)) {
      return false;
    }
    const double braking = scan_age + .25 + .5 * std::max(speed / .90, std::abs(wz) / 1.50);
    if (!execution_arc_clear(points, vx, vy, wz, half_length, half_width, braking)) {
      return false;
    }
    // Match UnitreeNearGuard's measured returns and 1 cm measurement margin.
    // Previously these returns could reject a command only AFTER DWB selected
    // it, so the same physically unexecutable walking/turning arc kept winning.
    const double native_braking = native_age+.25+.5*std::max(speed/.90,std::abs(wz)/1.50);
    if (!native_clear(vx,vy,wz,native_braking)) {
      return false;
    }
    // Sweep the projected counterpart of the raw HAP stop region as well.
    // A body-safe arc can still approach a person closely enough to latch
    // that interlock and leave the controller unable to finish the detour.
    // The raw sensor remains authoritative for points already in the region.
    if (near_guard_half_width > 0.0 && std::isfinite(execution_arc_contact_time(
        raw, vx, vy, wz, (near_guard_end - near_guard_start) * 0.5,
        near_guard_half_width, braking, (near_guard_start + near_guard_end) * 0.5, true)))
    {
      return false;
    }
    // Match the gate's soft contact-time slowdown instead of treating its
    // entire approach horizon as a hard obstacle. Keep the full-speed braking
    // test above: a gentle slowdown must never excuse an imminent collision.
    // Score a little beyond the gate horizon so a currently legal walking
    // arc about to fall below gait can yield to an equally fast clear arc.
    // This is a preference only. Preserve the original hard rejection test.
    constexpr double reserve = .15;
    const double contact_horizon = scan_age + response_time + approach_time;
    double contact = std::numeric_limits<double>::infinity();
    if (vx > 1.e-6) {
      contact = execution_arc_contact_time(
        raw, vx, vy, wz, half_length, half_width, contact_horizon);
    }
    if (speed > 1.e-6) {
      contact = std::min(contact, execution_arc_contact_time(
        memory, vx, vy, wz, half_length, half_width, contact_horizon));
    }
    if (std::isfinite(contact)) {
      const double scale = std::clamp(
        (contact - scan_age - response_time) / approach_time, 0.0, 1.0);
      if (speed * scale + 1.e-5 < minimum_translation) {return false;}
    }
    if (gait_cost && vx > 0. && speed >= minimum_translation) {
      const double floor_time = scan_age + response_time + approach_time * minimum_translation / speed;
      if (!std::isfinite(contact) && floor_time + reserve > contact_horizon) {
        contact = std::min(
          execution_arc_contact_time(raw, vx, vy, wz, half_length, half_width, floor_time + reserve),
          execution_arc_contact_time(memory, vx, vy, wz, half_length, half_width, floor_time + reserve));
      }
      *gait_cost = .65 * std::clamp(1. - (contact - floor_time) / reserve, 0., 1.);
      // A thin post can first appear in the native stream. Prefer an arc
      // that will still pass the braking check a few control cycles later.
      if (!native_clear(vx, vy, wz, native_braking + reserve)) {
        *gait_cost = std::max(*gait_cost, .65);
      }
      // Compare the same distance along each arc. Merely slowing down
      // on the interrupted line should not win over steering past it.
      if (!interrupted_at.empty() && !execution_arc_clear(
          interrupted_at, vx, vy, wz, half_length, half_width, .45 / speed))
      {
        *gait_cost = std::max(*gait_cost, .65 * interruption_weight);
      }
    }
    return true;
  }
};

class ExecutionSafety
{
public:
  ExecutionSafety(
    const rclcpp_lifecycle::LifecycleNode::SharedPtr & node, const std::string & controller,
    std::string base_frame)
  : clock_(node->get_clock()), base_frame_(std::move(base_frame))
  {
    const auto prefix = controller + ".execution_safety.";
    nav2_util::declare_parameter_if_not_declared(
      node, prefix + "enabled", rclcpp::ParameterValue(false));
    enabled_ = node->get_parameter(prefix + "enabled").as_bool();
    if (!enabled_) {return;}
    auto parameter = [&](const std::string & key, double value) {
        nav2_util::declare_parameter_if_not_declared(
          node, prefix + key, rclcpp::ParameterValue(value));
        return node->get_parameter(prefix + key).as_double();
      };
    const double front = parameter("body_front", 0.0), rear = parameter("body_rear", 0.0);
    half_length_ = std::max(front, rear);
    half_width_ = parameter("body_half_width", 0.0);
    minimum_ = parameter("minimum_translation", .22);
    nav2_util::declare_parameter_if_not_declared(
      node, prefix + "point_model", rclcpp::ParameterValue(false));
    const bool point_model = node->get_parameter(prefix + "point_model").as_bool();
    if (!std::isfinite(front) || !std::isfinite(rear) || !std::isfinite(half_width_) ||
      !std::isfinite(minimum_) || minimum_ <= 0.0 ||
      (point_model ? (front != 0.0 || rear != 0.0 || half_width_ != 0.0) :
      std::min({front, rear, half_width_}) <= 0.0))
    {throw std::runtime_error("Execution geometry must match the explicit point/rectangle model");}
    near_guard_start_ = parameter("raw_sensor_x", .14);
    const double raw_guard_front = std::max(front, .38);
    near_guard_end_ = raw_guard_front + .05;
    near_guard_half_width_ = std::max(half_width_, .15) + .03;
    if (!std::isfinite(near_guard_start_) || near_guard_start_ >= raw_guard_front) {
      throw std::runtime_error("Invalid HAP position for the predicted near-contact guard");
    }
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    contact_sub_ = node->create_subscription<geometry_msgs::msg::PointStamped>(
      "/safety/interrupted_contact", qos,
      [this](geometry_msgs::msg::PointStamped::ConstSharedPtr m) {
        if (m->header.frame_id.empty() || !std::isfinite(m->point.x) ||
          !std::isfinite(m->point.y)) {return;}
        std::lock_guard<std::mutex> lock(mutex_);
        contact_ = m;
        contact_received_ = steady();
      });
    rejected_sub_ = node->create_subscription<geometry_msgs::msg::TwistStamped>(
      "/safety/rejected_gait", qos, [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr m) {
        if (m->header.frame_id != base_frame_) {return;}
        std::lock_guard<std::mutex> lock(mutex_);
        rejected_stamp_ = rclcpp::Time(m->header.stamp).seconds();
        rejected_received_ = steady();
        rejected_gait_ = std::make_shared<geometry_msgs::msg::Twist>(m->twist);
      });
    nav2_util::declare_parameter_if_not_declared(
      node, prefix+"memory_required", rclcpp::ParameterValue(true));
    memory_required_=node->get_parameter(prefix+"memory_required").as_bool();
    nav2_util::declare_parameter_if_not_declared(
      node, prefix+"unitree_constraints_required", rclcpp::ParameterValue(false));
    native_required_ = node->get_parameter(prefix+"unitree_constraints_required").as_bool();
    if (native_required_) {
      native_sub_ = node->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/safety/native_near_constraints",qos,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
          std::lock_guard<std::mutex> lock(mutex_);
          native_supported_=false; native_points_.clear(); native_evidence_age_=0.;
          native_frame_=m->header.frame_id;
          native_stamp_=rclcpp::Time(m->header.stamp).seconds();native_received_=steady();
          if (native_frame_=="unavailable" || m->height!=1 || m->point_step<12 ||
            m->data.size()<static_cast<std::size_t>(m->width)*m->point_step) {return;}
          int ox=-1,oy=-1,oa=-1;
          for (const auto & f:m->fields) {
            if (f.datatype!=sensor_msgs::msg::PointField::FLOAT32 || f.count!=1 ||
              f.offset+4>m->point_step) {continue;}
            if (f.name=="x") {ox=f.offset;}
            if (f.name=="y") {oy=f.offset;}
            if (f.name=="evidence_age") {oa=f.offset;}
          }
          if (ox<0 || oy<0 || oa<0) {return;}
          for (std::size_t i=0;i<m->width;++i) {
            const auto * data=m->data.data()+i*m->point_step;
            const double x=read_float(data+ox,m->is_bigendian);
            const double y=read_float(data+oy,m->is_bigendian);
            const double age=read_float(data+oa,m->is_bigendian);
            if (!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(age)||age<0.||age>.35) {return;}
            native_points_.push_back({x,y}); native_evidence_age_=std::max(native_evidence_age_,age);
          }
          native_supported_=true;
        });
    }
    scan_sub_ = node->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan_safety", qos, [this](sensor_msgs::msg::LaserScan::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex_);
        scan_points_.clear();observed_floor_.clear();
        scan_supported_ = m->header.frame_id == base_frame_;
        scan_stamp_ = rclcpp::Time(m->header.stamp).seconds();
        scan_received_ = steady();
        if (!scan_supported_) {return;}
        unsigned int front_beams = 0;
        for (std::size_t i = 0; i < m->ranges.size(); ++i) {
          const double r = m->ranges[i], angle = m->angle_min + i * m->angle_increment;
          const bool hit = std::isfinite(r) && r >= m->range_min && r <= m->range_max;
          // Only +inf free bins carry negative measured floor distance.
          // Finite obstacle heights and malformed metadata cannot clear space.
          if (std::isinf(r) && r>0. && m->intensities.size()==m->ranges.size()) {
            const double d=-m->intensities[i];
            if (std::isfinite(d) && d>=m->range_min && d<=m->range_max && d>0.) {
              observed_floor_.push_back({d*std::cos(angle),d*std::sin(angle)});
            }
          }
          if (hit) {
            scan_points_.push_back({r * std::cos(angle), r * std::sin(angle)});
          }
          if (std::abs(angle) <= .35 && (hit || (std::isinf(r) && r > 0.0))) {
            ++front_beams;
          }
        }
        front_observed_ = front_beams >= 2;
      });
    if (memory_required_) {memory_sub_ = node->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/safety/remembered_obstacles", qos, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex_);
        memory_points_.clear(); memory_supported_ = false;
        memory_frame_ = m->header.frame_id;
        memory_stamp_ = rclcpp::Time(m->header.stamp).seconds();
        memory_received_ = steady();
        if (memory_frame_ == "unavailable" || m->height != 1 || m->point_step < 8 ||
          m->data.size() < static_cast<std::size_t>(m->width) * m->point_step) {return;}
        int ox = -1, oy = -1;
        for (const auto & f : m->fields) {
          if (f.datatype != sensor_msgs::msg::PointField::FLOAT32 ||
            f.count != 1 || f.offset + 4 > m->point_step) {continue;}
          if (f.name == "x") {ox = f.offset;}
          if (f.name == "y") {oy = f.offset;}
        }
        if (ox < 0 || oy < 0) {return;}
        for (std::size_t i = 0; i < m->width; ++i) {
          const auto * data = m->data.data() + i * m->point_step;
          const double x = read_float(data + ox, m->is_bigendian);
          const double y = read_float(data + oy, m->is_bigendian);
          if (!std::isfinite(x) || !std::isfinite(y)) {return;}
          memory_points_.push_back({x, y});
        }
        memory_supported_ = true;
      });}
  }

  bool enabled() const {return enabled_;}
  double minimum() const {return minimum_;}

  ExecutionContext snapshot(const std::string & frame, double x, double y, double yaw)
  {
    ExecutionContext result; result.enabled = enabled_;
    if (!enabled_) {return result;}
    std::lock_guard<std::mutex> lock(mutex_);
    const double now = clock_->now().seconds(), receive_now = steady();
    const double scan_age = now - scan_stamp_, memory_age = now - memory_stamp_;
    result.ready = scan_supported_ &&
      // Match scan_safety_gate's 250 ms freshness bound. A controller or
      // recovery must not accept observations the final gate already rejects.
      scan_age >= -.1 && scan_age <= .25 && receive_now - scan_received_ <= .25;
    if (memory_required_) {
      result.ready=result.ready && memory_supported_ && memory_frame_==frame &&
        memory_age>=-.05 && memory_age<=.75 && receive_now-memory_received_<=.75;
    }
    const double native_snapshot_age=now-native_stamp_;
    if (native_required_) {
      result.ready=result.ready && native_supported_ && native_frame_==frame &&
        native_snapshot_age>=-.05 && native_snapshot_age<=.20 &&
        receive_now-native_received_<=.20;
      result.native_age=std::max(0.,native_snapshot_age)+native_evidence_age_+.10;
    }
    if (now >= rejected_stamp_ && now - rejected_stamp_ <= .40 &&
      receive_now - rejected_received_ <= .40)
    {
      result.rejected_gait = rejected_gait_;
    }
    result.half_length = half_length_; result.half_width = half_width_;
    result.minimum_translation = minimum_;
    result.near_guard_start = near_guard_start_;
    result.near_guard_end = near_guard_end_;
    result.near_guard_half_width = near_guard_half_width_;
    // Reserve one control/transport interval beyond the current scan age.
    result.scan_age = std::max(0.0, scan_age) + .10;
    if (!result.ready) {return result;}
    result.front_observed = front_observed_;
    result.raw = scan_points_;
    result.observed_rays=scan_points_;
    result.observed_rays.insert(result.observed_rays.end(),observed_floor_.begin(),observed_floor_.end());
    const double c = std::cos(yaw), s = std::sin(yaw);
    if (contact_ && contact_->header.frame_id == frame) {
      const double age = now - rclcpp::Time(contact_->header.stamp).seconds();
      if (age >= 0. && age < .40 && receive_now - contact_received_ < .40) {
        const double dx = contact_->point.x - x, dy = contact_->point.y - y;
        const double forward = c * dx + s * dy;
        if (forward > half_length_) {
          result.interrupted_at.push_back({forward, -s * dx + c * dy});
          result.interruption_weight = std::min(1., (.40 - age) / .20);
        }
      }
    }
    if (memory_required_) {for (const auto & p : memory_points_) {
      const double dx = p.x - x, dy = p.y - y;
      result.memory.push_back({c * dx + s * dy, -s * dx + c * dy});
    }}
    if (native_required_) {
      for (const auto & p:native_points_) {
        const double dx=p.x-x,dy=p.y-y;
        result.native.push_back({c*dx+s*dy,-s*dx+c*dy});
      }
    }
    result.points = result.raw;
    result.points.insert(result.points.end(), result.memory.begin(), result.memory.end());
    result.points.insert(result.points.end(), result.native.begin(), result.native.end());
    return result;
  }

private:
  std::vector<ObstaclePoint> observed_floor_;
  static double steady()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static float read_float(const uint8_t * bytes, bool big_endian)
  {
    uint32_t bits = 0;
    for (int i = 0; i < 4; ++i) {bits |= uint32_t(bytes[big_endian ? 3 - i : i]) << (8 * i);}
    float result; std::memcpy(&result, &bits, sizeof(result)); return result;
  }
  rclcpp::Clock::SharedPtr clock_;
  bool enabled_{false}, scan_supported_{false}, memory_supported_{false};
  bool memory_required_{true};
  bool front_observed_{false};
  bool native_required_{false},native_supported_{false};
  double native_stamp_{-1.e30},native_received_{-1.e30},native_evidence_age_{0.};
  std::string native_frame_;
  std::vector<ObstaclePoint> native_points_;
  double half_length_{0.0}, half_width_{0.0}, minimum_{.22};
  double near_guard_start_{0.0}, near_guard_end_{0.0}, near_guard_half_width_{0.0};
  double scan_stamp_{-1.e30}, memory_stamp_{-1.e30};
  double scan_received_{-1.e30}, memory_received_{-1.e30};
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr rejected_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr contact_sub_;
  geometry_msgs::msg::PointStamped::ConstSharedPtr contact_;
  double contact_received_{-1.e30};
  geometry_msgs::msg::Twist::ConstSharedPtr rejected_gait_;
  double rejected_stamp_{-1.e30}, rejected_received_{-1.e30};
  std::string base_frame_, memory_frame_;
  std::mutex mutex_;
  std::vector<ObstaclePoint> scan_points_, memory_points_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr memory_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr native_sub_;
};
}  // namespace go2_navigation
#endif  // GO2_NAVIGATION__EXECUTION_SAFETY_HPP_
