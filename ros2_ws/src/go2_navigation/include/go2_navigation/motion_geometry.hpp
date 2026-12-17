// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__MOTION_GEOMETRY_HPP_
#define GO2_NAVIGATION__MOTION_GEOMETRY_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <iterator>
#include <vector>

namespace go2_navigation
{
struct ObstaclePoint
{
  double x, y, radius{0.0};
};

// Reverse recovery needs measured rear visibility, not an empty obstacle list.
// Five rear sectors must each have two finite returns beyond the swept box.
// Infinite scan ranges do not encode the observed distance and are not proof.
inline bool reverse_space_observed(
  const std::vector<ObstaclePoint> & points, double half_length, double half_width,
  double distance)
{
  int coverage[5] = {0,0,0,0,0};
  for (const auto & p:points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x >= 0.) {continue;}
    const double angle=std::atan2(p.y,-p.x);
    if (std::abs(angle)>.75) {continue;}
    const double required=std::min((half_length+distance+.03)/std::cos(angle),
      (half_width+.03)/std::max(1.e-6,std::abs(std::sin(angle))));
    if (std::hypot(p.x,p.y)<required) {continue;}
    const int bin=std::min(4,static_cast<int>((angle+.75)/.30));
    ++coverage[bin];
  }
  return std::all_of(std::begin(coverage),std::end(coverage),[](int n){return n>=2;});
}

struct MotionLimits
{
  double linear{0.90}, angular{1.55};
};

inline MotionLimits continuous_walking_command(
  double speed, double yaw, double previous_speed, double previous_yaw, double dt,
  double minimum = .22)
{
  // A preference for established walking only. Never delay a requested stop,
  // goal-approach creep, reverse, or transition to a pure pivot.
  if (speed < minimum || previous_speed < minimum || dt <= 0. || dt > .15) {
    return {speed,yaw};
  }
  return {std::clamp(speed,previous_speed-.85*dt,previous_speed+.85*dt),
    std::clamp(yaw,previous_yaw-.8*dt,previous_yaw+.8*dt)};
}

// On an established walk ease into higher speeds and let small steering
// corrections decay. A bend must not inherit the previous bend's yaw.
inline MotionLimits tracking_preference(
  double speed, double yaw, double last_speed, double last_yaw, double dt, double minimum)
{
  if (speed < minimum || last_speed < minimum || dt <= 0. || dt > .15) {
    return {speed, yaw};
  }
  const auto ramp = continuous_walking_command(speed, yaw, last_speed, last_yaw, dt, minimum);
  const double forward = std::min(ramp.linear, last_speed + .60 * dt);
  const double desired = yaw * (forward / speed);
  if (std::abs(yaw) < .08 && std::abs(last_yaw) < .08) {
    const double alpha = dt / (.10 + dt);
    const double steering = last_yaw + alpha * (desired - last_yaw);
    return {forward, std::abs(steering) < .015 ? 0. : steering};
  }
  // Limit lag to preserve the requested curvature in a tight bend.
  return {forward, std::clamp(ramp.angular, desired - .10, desired + .10)};
}

// Apply the same established-gait preference on short detour arcs as on DWB
// paths. A slower target must take effect immediately. Never carry the old
// steering direction through an inflection or into a straight segment.
inline MotionLimits short_arc_preference(
  double speed, double yaw, double last_forward, double last_yaw, double dt, double minimum)
{
  const auto ramp = continuous_walking_command(speed, yaw, last_forward, last_yaw, dt, minimum);
  if (speed < minimum || last_forward < minimum || dt <= 0. || dt > .15) {
    return {speed, yaw};
  }
  const double forward = std::min(speed, ramp.linear);
  // Preserve curvature through an S bend. A long yaw ramp at walking
  // speed otherwise carries the nose toward the outside post.
  const double desired = yaw * (forward / speed);
  const double lower = std::max(0., std::abs(desired) - .06);
  const double steering = std::clamp(ramp.angular * std::copysign(1., desired),
    lower, std::abs(desired));
  return {forward, std::copysign(steering, desired)};
}

// Keep the original close-range limits. Collision/braking checks may still stop.
constexpr double caution_min_linear = 0.40;
constexpr double caution_min_angular = 0.70;

// Same soft clearance policy as the final scan gate. Applying these bounds
// before DWB scoring keeps an angular cap from turning a valid walking sample
// into a sub-gait command downstream. Independent braking remains mandatory.
inline MotionLimits clearance_limits(
  const std::vector<ObstaclePoint> & points, double half_length, double half_width,
  bool pure_turn = false, bool straight_pass = false)
{
  double clearance = std::numeric_limits<double>::infinity();
  double passing_clearance = clearance;
  for (const auto & p : points) {
    if (pure_turn) {
      clearance = std::min(clearance,
        std::hypot(p.x, p.y) - std::hypot(half_length, half_width) - p.radius);
    } else if (p.x + p.radius >= 0.0 && p.x - p.radius <= 1.0) {
      const double lateral = std::max(std::abs(p.y) - half_width, 0.);
      const double gap = std::hypot(std::max(std::abs(p.x) - half_length, 0.), lateral) - p.radius;
      clearance = std::min(clearance, gap);
      if (straight_pass) {
        // Only reduce the soft forward slowdown for a clear side pass.
        // An approaching point in the travel corridor still limits speed.
        const double side = lateral - p.radius;
        passing_clearance = std::min(passing_clearance,
          std::max(gap, side + std::clamp(side - .25, 0., .15)));
      }
    }
  }
  const double blend = std::clamp(
    (clearance - (pure_turn ? 0.06 : 0.10)) / (pure_turn ? 0.14 : 0.25), 0.0, 1.0);
  // Extend the original curve only after reaching the old cruising limits.
  const double open = std::clamp((clearance - (pure_turn ? 0.20 : 0.35)) / 0.20, 0.0, 1.0);
  double linear = caution_min_linear * (1. + blend) + .10 * open;
  if (straight_pass && !pure_turn) {
    linear = caution_min_linear * (1. + std::clamp((passing_clearance - .10) / .25, 0., 1.)) +
      .10 * std::clamp((passing_clearance - .35) / .20, 0., 1.);
  }
  return {linear,
    caution_min_angular * (1. + blend) + 0.15 * open};
}

// Preview only soft caution along the measured motion. This is never proof
// of free space: the exact emitted arc still needs full collision checks.
inline MotionLimits anticipated_clearance_limits(
  const std::vector<ObstaclePoint> & points,double half_length,double half_width,
  double vx,double vy,double wz,bool pure_turn=false)
{
  const bool straight_pass = !pure_turn && std::isfinite(vx+vy+wz) &&
    vx >= .22 && std::abs(vy) <= .03 && std::abs(wz) <= .10;
  auto limits=clearance_limits(points,half_length,half_width,pure_turn,straight_pass);
  if (pure_turn || vx<.10 || !std::isfinite(vx+vy+wz)) {return limits;}
  std::vector<ObstaclePoint> future;future.reserve(points.size());
  for (const double t:{.20,.40,.60}) {
    const double angle=wz*t,c=std::cos(angle),s=std::sin(angle);
    const double dx=std::abs(wz)<1.e-6 ? vx*t : (vx*s-vy*(1.-c))/wz;
    const double dy=std::abs(wz)<1.e-6 ? vy*t : (vx*(1.-c)+vy*s)/wz;
    future.clear();
    for (const auto & p:points) {
      const double x=p.x-dx,y=p.y-dy;
      future.push_back({c*x+s*y,-s*x+c*y,p.radius});
    }
    const auto next=clearance_limits(future,half_length,half_width,false,straight_pass);
    limits.linear=std::min(limits.linear,next.linear);
    limits.angular=std::min(limits.angular,next.angular);
  }
  return limits;
}

// Smooth the preference envelope, never a collision/stop decision. Starting,
// stale feedback and clock jumps reset it instead of replaying old limits.
class SmoothCautionLimits
{
public:
  MotionLimits update(MotionLimits target,double now,double speed,double yaw,bool ready=true)
  {
    const double dt=now-last_time_;
    if (!ready || !std::isfinite(speed+yaw+now) ||
      (std::abs(speed)<.10 && std::abs(yaw)<.20) || dt<=0. || dt>.15) {
      value_=target;
    } else {
      const auto axis=[dt](double wanted,double previous,double measured,double fall,double rise) {
          if (wanted<previous) {
            return std::max(wanted,std::min(previous,std::max(wanted,std::abs(measured)))-fall*dt);
          }
          return std::min(wanted,previous+rise*dt);
        };
      value_={axis(target.linear,value_.linear,speed,.60,.45),
        axis(target.angular,value_.angular,yaw,1.20,.80)};
    }
    last_time_=now;
    return value_;
  }
private:
  MotionLimits value_;
  double last_time_{-1.e30};
};

// Prefer an ordinary cruise speed where measured clearance permits it, or a
// stable passing gait in a tight gap instead of an unnecessary pure pivot.
// This is a score, never permission to exceed collision or gait constraints.
inline double cruise_speed_cost(double speed, double clearance_limit, double preferred)
{
  if (clearance_limit <= 0. || preferred <= 0.) {return 0.;}
  const double target = std::min(clearance_limit, preferred);
  return std::max(0.0, (target-speed)/target);
}

inline bool continue_walking_alignment(
  double measured_speed, double command_speed, double command_age,
  double heading_error, double heading_limit, bool narrow)
{
  return !narrow && measured_speed >= .10 && command_speed >= .22 &&
         command_age >= 0. && command_age <= .30 &&
         std::abs(heading_error) <= heading_limit;
}

struct Corridor
{
  bool detected{false};
  double heading{0.0};  // Direction in the robot's current body frame.
  double left{0.0}, right{0.0}, start{0.0}, end{0.0};
  double width() const {return left - right;}
  double center() const {return 0.5 * (left + right);}
};

// Require paired, approximately parallel walls over >= 60 cm. A single thin
// obstacle, one wall, or a divergent corner cannot create a corridor mode.
// This is a motion preference, never evidence that unobserved space is free.
inline Corridor detect_corridor(
  const std::vector<ObstaclePoint> & points, double heading,
  double maximum_width = 1.2, double probe_distance = 1.6)
{
  constexpr double bin_size = 0.2;
  const int count = static_cast<int>(std::floor(probe_distance / bin_size));
  if (count < 3 || !std::isfinite(heading) || maximum_width <= 0.0) {return {};}
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> left(count, inf), right(count, -inf);
  const double c = std::cos(heading), s = std::sin(heading);
  for (const auto & p : points) {
    const double x = c * p.x + s * p.y, y = -s * p.x + c * p.y;
    const int bin = static_cast<int>(std::floor(x / bin_size));
    if (bin < 0 || bin >= count) {continue;}
    if (y > 0.0) {left[bin] = std::min(left[bin], y - p.radius);}
    if (y < 0.0) {right[bin] = std::max(right[bin], y + p.radius);}
  }
  for (int first = 0; first + 2 < count; ++first) {
    double lo_left = inf, hi_left = -inf, lo_right = inf, hi_right = -inf;
    int last = first;
    for (; last < count; ++last) {
      const double width = left[last] - right[last];
      if (!std::isfinite(width) || width <= 0.0 || width > maximum_width) {break;}
      const double next_lo_left = std::min(lo_left, left[last]);
      const double next_hi_left = std::max(hi_left, left[last]);
      const double next_lo_right = std::min(lo_right, right[last]);
      const double next_hi_right = std::max(hi_right, right[last]);
      if (next_hi_left - next_lo_left > 0.10 || next_hi_right - next_lo_right > 0.10) {break;}
      lo_left = next_lo_left; hi_left = next_hi_left;
      lo_right = next_lo_right; hi_right = next_hi_right;
    }
    if (last - first >= 3) {
      return {true, heading, lo_left, hi_right, first * bin_size, last * bin_size};
    }
  }
  return {};
}

// Maximum small heading error that fits a long rectangular body in a straight
// corridor. Returns zero when the current lateral position has no margin.
inline double corridor_heading_tolerance(
  const Corridor & corridor, double half_length, double half_width, double margin = 0.02)
{
  const double available = std::min(corridor.left, -corridor.right) - margin;
  if (!corridor.detected || available <= half_width) {return 0.0;}
  const double peak_angle = std::atan2(half_length, half_width);
  if (available >= std::hypot(half_length, half_width)) {return peak_angle;}
  double low = 0.0, high = peak_angle;
  for (int i = 0; i < 32; ++i) {
    const double angle = 0.5 * (low + high);
    if (half_width * std::cos(angle) + half_length * std::sin(angle) <= available) {
      low = angle;
    } else {high = angle;}
  }
  return low;
}

// The sampled global path is quantized. Use its tangent as the reference and
// look for longer, more parallel wall support within a small heading range.
inline Corridor detect_path_corridor(
  const std::vector<ObstaclePoint> & points, double heading, double maximum_width)
{
  auto best = detect_corridor(points, heading, maximum_width);
  for (const double offset : {-0.10, 0.10, -0.20, 0.20}) {
    const auto candidate = detect_corridor(points, heading + offset, maximum_width);
    if (!candidate.detected) {continue;}
    if (!best.detected || candidate.end - candidate.start > best.end - best.start + 0.05 ||
      (std::abs((candidate.end - candidate.start) - (best.end - best.start)) < 0.05 &&
      candidate.width() > best.width() + 0.01))
    {
      best = candidate;
    }
  }
  return best;
}

inline double corridor_center_yaw(const Corridor & corridor, double speed, double lookahead)
{
  // Ignore centimetre-scale wall quantization in the steering preference only.
  // The unmodified points still determine every footprint/collision check.
  const auto deadband = [](double value, double band) {
      return std::copysign(std::max(0., std::abs(value) - band), value);
    };
  const double center = deadband(corridor.center(), .015);
  const double heading = deadband(corridor.heading, .025);
  lookahead = std::max(.65, lookahead);
  const double y = std::sin(heading) * lookahead + std::cos(heading) * center;
  return std::clamp(2.0 * speed * y / (lookahead * lookahead + center * center), -0.30, 0.30);
}

inline bool path_enters_corridor(
  const Corridor & corridor, const std::vector<ObstaclePoint> & path)
{
  if (!corridor.detected) {return false;}
  const double c = std::cos(corridor.heading), s = std::sin(corridor.heading);
  for (const auto & p : path) {
    const double x = c * p.x + s * p.y, y = -s * p.x + c * p.y;
    if (x >= corridor.start + 0.1 && x <= corridor.end - 0.1 &&
      y > corridor.right && y < corridor.left) {return true;}
  }
  return false;
}

// Soft command continuity: direction changes remain available when required
// for collision avoidance. Goal changes and stale history are handled by caller.
inline double continuity_cost(
  double vx, double vy, double wz, double previous_x, double previous_y, double previous_wz)
{
  const double translation = std::hypot(vx - previous_x, vy - previous_y) / 0.65;
  const double yaw = std::abs(wz - previous_wz) / 1.4;
  const double reversal = wz * previous_wz < 0.0 &&
    std::min(std::abs(wz), std::abs(previous_wz)) > 0.15 ? 1.0 : 0.0;
  // Prefer a checked walking arc over dropping the gait to pivot when they
  // otherwise score similarly. A necessary stop or pivot still stays feasible.
  const double pivot = std::hypot(previous_x, previous_y) > 0.10 &&
    std::hypot(vx, vy) < 1.e-5 && std::abs(wz) > 1.e-5 ? 0.45 : 0.0;
  return translation + yaw + reversal + pivot;
}

// A quadruped needs time to establish yaw motion. Do not alternate the only
// two remaining pure-turn candidates every few controller cycles. This is a
// bounded preference: a blocked committed turn releases immediately, and
// translation/new goals are never constrained by it.
class PureTurnCommitment
{
public:
  void reset() {direction_ = 0.; until_ = 0.;}
  double direction() const {return direction_;}
  bool permits(double vx, double vy, double wz, double now, bool can_continue) const
  {
    return std::hypot(vx, vy) > 1.e-5 || std::abs(wz) < 1.e-5 ||
           direction_ == 0. || wz * direction_ >= 0. || !can_continue || now >= until_;
  }
  void record(double vx, double vy, double wz, double now, double seconds)
  {
    if (std::hypot(vx, vy) > 1.e-5 || std::abs(wz) < 1.e-5 || seconds <= 0.) {
      reset(); return;
    }
    if (direction_ == 0. || wz * direction_ < 0.) {
      direction_ = std::copysign(1., wz); until_ = now + seconds;
    }
  }

  void observed_progress(double now, double seconds)
  {
    if (direction_ != 0.0) {until_ = now + seconds;}
  }

private:
  double direction_{0.}, until_{0.};
};

// Command publication is not physical yaw progress. A checked but unexecuted
// pivot must yield to another checked direction or a walking arc. Keep the
// progress timer independent of same-goal replans and tiny yaw fluctuations.
class PureTurnProgress
{
public:
  void reset() {direction_ = 0.; stalled_ = progress_ = false;}
  void observe(double yaw, double now)
  {
    progress_ = false;
    if (direction_ == 0.) {return;}
    if (now < last_time_ || now-last_time_ > .75) {reset(); return;}
    last_time_ = now;
    if (direction_*std::remainder(yaw-progress_yaw_, 2.*3.14159265358979323846) >= .08) {
      progress_yaw_ = yaw; since_ = now; progress_ = true;
    }
    stalled_ = now-since_ >= 1.25;
  }
  void record(double vx, double vy, double wz, double yaw, double now)
  {
    if (std::hypot(vx,vy) > 1.e-5 || std::abs(wz) < 1.e-5) {reset(); return;}
    if (direction_ == 0. || wz*direction_ < 0.) {
      direction_ = std::copysign(1.,wz); progress_yaw_ = yaw;
      since_ = last_time_ = now; stalled_ = false;
    }
  }
  bool progressed() const {return progress_;}
  bool stalled() const {return stalled_;}
  bool permits(double vx,double vy,double wz) const
  {
    return !stalled_ || std::hypot(vx,vy)>1.e-5 || wz*direction_<=0.;
  }
private:
  double direction_{0.},progress_yaw_{0.},since_{0.},last_time_{0.};
  bool stalled_{false},progress_{false};
};

class AlignmentHandoff
{
public:
  void reset() {blocked_ = false;}
  void blocked(double path_heading) {blocked_ = true; heading_ = path_heading;}
  bool tracking(double path_heading, double error, double tolerance)
  {
    if (std::abs(error) <= tolerance ||
      std::abs(std::remainder(path_heading - heading_, 2.0 * 3.14159265358979323846)) > 0.5)
    {
      blocked_ = false;
    }
    return blocked_;
  }
private:
  bool blocked_{false};
  double heading_{0.0};
};
}  // namespace go2_navigation
#endif
