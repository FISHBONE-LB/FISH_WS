#ifndef POINTCLOUD_TO_LASERSCAN__LOW_RETURN_CONFIRMATION_HPP_
#define POINTCLOUD_TO_LASERSCAN__LOW_RETURN_CONFIRMATION_HPP_

#include <array>
#include <deque>
#include <map>
#include "pointcloud_to_laserscan/scan_projection.hpp"
#include "pointcloud_to_laserscan/ground_plane.hpp"

namespace pointcloud_to_laserscan
{
// Narrow L1 near-floor outlier gate, not a larger self mask or floor threshold.
// Rejected returns are UNKNOWN: callers must never use them to clear space.
class LowReturnConfirmation
{
public:
  void reset() {previous_.clear(); stamp_=-1.;}

  std::vector<bool> keep(const std::vector<Eigen::Vector3d> & points,
    const GroundPlane & ground, double threshold, double stamp,
    const Eigen::Matrix3d & rotation, const Eigen::Vector3d & translation,
    bool measured_pose_and_ground, double scan_age=.4)
  {
    std::vector<bool> result(points.size(),true);
    if (!measured_pose_and_ground || !ground.valid || !std::isfinite(stamp) ||
      !rotation.allFinite() || !translation.allFinite() || threshold<.099 || threshold>.101 ||
      !std::isfinite(scan_age) || scan_age<-.05 || scan_age>.4)
    {reset();return result;}
    // A replay, missing scans or a localization discontinuity must not extend
    // confirmation indefinitely. In these cases retain positive observations.
    const bool discontinuity=stamp_<0. || stamp<=stamp_ || stamp-stamp_>.12 ||
      (translation-origin_).norm()>.20 || (rotation-rotation_).norm()>.4;
    if (discontinuity) {previous_.clear();}
    double protected_gap=.15;
    if (!discontinuity) {
      const double dt=stamp-stamp_;
      const double linear=(translation-origin_).norm()/dt;
      const double angular=std::acos(std::clamp(
        ((rotation_.transpose()*rotation).trace()-1.)*.5,-1.,1.))/dt;
      // Bound travel of every footprint corner through scan age, the gate's
      // reaction allowance, one confirmation interval, and braking. Never
      // postpone a positive return within this envelope. These decelerations
      // match turn_clearance.py; taking the sum is conservative for an arc.
      const double reaction=std::max(0.,scan_age)+.25+.12;
      protected_gap+=linear*(reaction+.5*linear/.90)+
        std::hypot(.38,.175)*angular*(reaction+.5*angular/1.50);
    }
    std::map<std::array<int,3>,Eigen::Vector3d> cells;
    std::vector<std::size_t> candidates;
    for (std::size_t i=0;i<points.size();++i) {
      const auto & p=points[i];
      if (!p.allFinite() || p.head<2>().squaredNorm()>1.21) {continue;}
      const double h=ground.height(p);
      if (h<threshold || h>.20) {continue;}
      cells.emplace(std::array<int,3>{{static_cast<int>(std::floor(p.x()/.02)),
        static_cast<int>(std::floor(p.y()/.02)),static_cast<int>(std::floor(p.z()/.02))}},p);
      // Keep all returns within 15 cm of the configured body envelope, and
      // every return above 12 cm. Do not delay immediate contact protection.
      const double dx=std::max(0.,std::abs(p.x())-.38);
      const double dy=std::max(0.,std::abs(p.y())-.175);
      if (h<=.12 && p.head<2>().squaredNorm()<=1. && std::hypot(dx,dy)>protected_gap) {
        candidates.push_back(i);
      }
    }
    // Bound work even for malformed/dense inputs; overload preserves obstacles.
    if (cells.size()>2048 || candidates.size()>512) {reset();return result;}
    std::vector<Eigen::Vector3d> current;
    current.reserve(cells.size());
    for (const auto & cell:cells) {current.push_back(rotation*cell.second+translation);}
    if (!discontinuity) {
      for (const auto i:candidates) {
        const auto & p=points[i];
        int support=0;
        for (const auto & cell:cells) {
          if ((cell.second-p).squaredNorm()<=.06*.06 && ++support>=3) {break;}
        }
        if (support>=3) {continue;}  // A measured low object is immediate.
        const Eigen::Vector3d world=rotation*p+translation;
        bool repeated=false;
        for (const auto & old:previous_) {
          if ((world-old).squaredNorm()<=.04*.04) {repeated=true;break;}
        }
        result[i]=repeated;  // One additional fresh scan, in odometry coordinates.
      }
    }
    previous_=std::move(current);stamp_=stamp;origin_=translation;rotation_=rotation;
    return result;
  }
private:
  std::vector<Eigen::Vector3d> previous_;
  double stamp_{-1.};
  Eigen::Vector3d origin_{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d rotation_{Eigen::Matrix3d::Identity()};
};

// The L1 sometimes produces a compact group at the floor threshold for one
// scan. Neighbours in that same group are not independent evidence for a
// lasting map entry. Apply this ONLY to the XYZ stream after forming the
// live scan. Pending points still block their rays and never clear space.
class FrontLowReturnHistory
{
public:
  using Point = std::array<float, 3>;
  void filter(std::vector<Point> & obstacles, const GroundPlane & ground, double threshold,
    double stamp, const Eigen::Matrix3d & rotation, const Eigen::Vector3d & origin,
    bool measured_pose_and_ground, double age)
  {
    if (!measured_pose_and_ground || !ground.valid || !ground.normal.allFinite() ||
      !std::isfinite(ground.offset) || !std::isfinite(stamp) || !rotation.allFinite() ||
      !origin.allFinite() || !(threshold >= .099 && threshold <= .101) ||
      !(age >= -.05 && age <= .4))
    {
      history_.clear();
      return;
    }
    if (!history_.empty() && (stamp <= history_.back().stamp ||
      stamp - history_.back().stamp > .12 || (origin - origin_).norm() > .20 ||
      (rotation - rotation_).norm() > .4))
    {
      history_.clear();
    }
    origin_ = origin;
    rotation_ = rotation;
    while (!history_.empty() && stamp - history_.front().stamp > .24) {
      history_.pop_front();
    }

    // Work in the yaw-only footprint frame for the front corridor and in
    // odometry for matching. A narrow low object may move across grid edges.
    const auto planar = planar_from_body(rotation);
    Frame current{stamp, {}};
    std::vector<std::size_t> indices;
    std::vector<Eigen::Vector3d> higher;
    for (std::size_t i = 0; i < obstacles.size(); ++i) {
      const auto & xyz = obstacles[i];
      const Eigen::Vector3d p(xyz[0], xyz[1], xyz[2]);
      const Eigen::Vector3d q = planar * p;
      if (q.x() < .45 || q.x() > 1.08 || std::abs(q.y()) > .35) {continue;}
      const double height = ground.height(p);
      if (height > .12) {
        higher.push_back(q);
      } else if (height >= threshold - 1.e-6 && q.x() > .38 + .15 &&
        q.x() <= 1. && std::abs(q.y()) <= .175 + .10)
      {
        indices.push_back(i);
        current.points.push_back(rotation * p + origin);
      }
      // Bound the work on dense scenes. Preserve all positives on overload.
      if (indices.size() > 512 || higher.size() > 512) {
        history_.clear();
        return;
      }
    }

    std::vector<bool> pending(obstacles.size(), false);
    for (std::size_t k = 0; k < indices.size(); ++k) {
      const auto & xyz = obstacles[indices[k]];
      const Eigen::Vector3d q = planar * Eigen::Vector3d(xyz[0], xyz[1], xyz[2]);
      // Preserve the foot of a taller object, even on its first observation.
      if (std::any_of(higher.begin(), higher.end(), [&](const Eigen::Vector3d & other) {
          return (q - other).head<2>().squaredNorm() <= .07 * .07;
        })) {continue;}
      int matches = 0;
      for (const auto & frame : history_) {
        const auto & world = current.points[k];
        if (std::any_of(frame.points.begin(), frame.points.end(), [&](const Eigen::Vector3d & prior) {
            return (world - prior).squaredNorm() <= .04 * .04;
          })) {++matches;}
      }
      pending[indices[k]] = matches < 2;
    }
    // At 15 Hz require three of four scans, including the current one.
    // Empty scans count as misses. Never synthesize or replay endpoints.
    history_.push_back(std::move(current));
    if (history_.size() > 3) {history_.pop_front();}
    std::size_t kept = 0;
    for (std::size_t i = 0; i < obstacles.size(); ++i) {
      if (!pending[i]) {obstacles[kept++] = obstacles[i];}
    }
    obstacles.resize(kept);
  }
private:
  struct Frame {double stamp; std::vector<Eigen::Vector3d> points;};
  std::deque<Frame> history_;
  Eigen::Vector3d origin_{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d rotation_{Eigen::Matrix3d::Identity()};
};
}  // namespace pointcloud_to_laserscan
#endif
