// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__CROSSING_PREFERENCE_HPP_
#define GO2_NAVIGATION__CROSSING_PREFERENCE_HPP_

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "dwb_msgs/msg/trajectory2_d.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "rclcpp/time.hpp"

namespace go2_navigation
{
// Optional advice for DWB only. A missing, malformed or expired snapshot
// restores ordinary scoring. No forecast becomes a costmap obstacle.
class CrossingPreference
{
public:
  using Cloud = sensor_msgs::msg::PointCloud2;

  void prepare(const Cloud::ConstSharedPtr & cloud, const std::string & frame,
    double now, const geometry_msgs::msg::Pose2D & pose, double cruise,
    double length, double width, double path_heading)
  {
    points_.clear();
    active_ = false;
    pass_side_ = 0.;
    heading_ = path_heading;
    if (!cloud || cloud->header.frame_id != frame || !cloud->width ||
      cloud->width > 512 || cloud->height != 1 || cloud->is_bigendian ||
      cloud->fields.size() != 4 || cloud->point_step != 16 ||
      cloud->row_step != 16 * cloud->width || cloud->data.size() != cloud->row_step ||
      cloud->header.stamp.sec < 0 || cloud->header.stamp.nanosec >= 1000000000u ||
      cruise <= 0. || length <= 0. || width <= 0.) {return;}
    const double age = now - rclcpp::Time(cloud->header.stamp).seconds();
    if (!(age >= 0. && age <= .20)) {return;}
    const char * names[] = {"x", "y", "vx", "vy"};
    for (unsigned i=0; i<4; ++i) {
      const auto & f = cloud->fields[i];
      if (f.name != names[i] || f.offset != i*4 || f.count != 1 ||
        f.datatype != sensor_msgs::msg::PointField::FLOAT32) {return;}
    }
    length_ = length;
    width_ = width;
    cruise_ = cruise;
    horizon_ = 1.40 - age;
    const double c = std::cos(pose.theta), s = std::sin(pose.theta);
    for (unsigned i=0; i<cloud->width; ++i) {
      float p[4];
      std::memcpy(p, &cloud->data[16*i], sizeof(p));
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
        !(std::hypot(p[2], p[3]) <= 2.51)) {continue;}
      const MovingPoint point{p[0]+p[2]*age, p[1]+p[3]*age, p[2], p[3]};
      const double dx=point.x-pose.x, dy=point.y-pose.y;
      if (std::hypot(dx,dy) > 3.5) {continue;}
      points_.push_back(point);
      // Only change the ranking if the normal forward gait is threatened.
      for (double t=.05; t <= horizon_; t+=.05) {
        const double x=dx+point.vx*t, y=dy+point.vy*t;
        if (std::abs(c*x+s*y-cruise*t) > length+.05 ||
          std::abs(-s*x+c*y) > width+.05) {continue;}
        // Prefer passing behind a crossing, never racing the moving front.
        // Competing directions leave the normal planner in charge.
        const double side = std::copysign(1.,s*point.vx-c*point.vy);
        if (active_ && pass_side_ != side) {active_=false; return;}
        pass_side_=side;
        active_=true;
        break;
      }
    }
  }

  static constexpr double neutral = 12.;

  bool active() const {return active_;}

  double cost(const dwb_msgs::msg::Trajectory2D & trajectory) const
  {
    if (!active_) {return 0.;}
    // A common cost leaves the original ordering intact unless an arc at
    // cruising speed actually clears the crossing. Slowing down to let the
    // track pass never earns the steering preference.

    // Humble's StandardTrajectoryGenerator can append a final duplicate
    // pose. The first time offset is zero at the initial pose. Only score
    // positions for which a time offset actually exists.
    const auto count = trajectory.time_offsets.size();
    if (trajectory.velocity.x < .95*cruise_ || trajectory.velocity.theta*pass_side_ <= 0. || !count ||
      trajectory.poses.size() < count || trajectory.poses.size() > count+1) {return neutral;}
    double clearance=.08;
    double last=-1.;
    for (size_t i=0; i<count; ++i) {
      const auto & dt=trajectory.time_offsets[i];
      const double t=dt.sec+dt.nanosec*1.e-9;
      if (t < 0. || t < last) {return neutral;}
      if (t > horizon_) {break;}
      last=t;
      const auto & q=trajectory.poses[i];
      // Do not trade forward progress for a clearance score by curling
      // around in place. Bound departure relative to the route, not the
      // changing body heading on successive controller cycles.
      if (std::cos(q.theta-heading_) < .10) {return neutral;}
      const double c=std::cos(q.theta), s=std::sin(q.theta);
      for (const auto & p:points_) {
        const double x=p.x+p.vx*t-q.x, y=p.y+p.vy*t-q.y;
        const double gap=std::max(std::abs(c*x+s*y)-length_, std::abs(-s*x+c*y)-width_);
        if (gap <= .03) {return neutral;}
        clearance=std::min(clearance,gap);
      }
    }
    if (last < horizon_-.20) {return neutral;}
    return neutral * std::clamp((.08-clearance)/.05, 0., 1.);
  }

private:
  struct MovingPoint {double x,y,vx,vy;};
  std::vector<MovingPoint> points_;
  bool active_{false};
  double pass_side_{0.}, heading_{0.};
  double cruise_{0.}, length_{0.}, width_{0.}, horizon_{0.};
};
}  // namespace go2_navigation
#endif
