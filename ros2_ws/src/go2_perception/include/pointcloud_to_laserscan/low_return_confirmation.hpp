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
    bool measured_pose_and_ground, double age,
    const std::vector<Eigen::Vector3d> & samples = {})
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
    Frame current{stamp, {}, {}};
    std::vector<Eigen::Vector2d> floor;
    // A low patch that alternates with a lower surface in the same world
    // column needs independent scans. These samples never authorize clearing.
    for (const auto & p : samples) {
      if (!p.allFinite()) {continue;}
      const double h = ground.height(p);
      if (h < -.025 || h > .085) {continue;}
      const Eigen::Vector3d q = planar * p;
      if (q.x() < .19 || q.x() > 1.1 || std::abs(q.y()) > .45) {continue;}
      if (h <= .025) {
        floor.push_back(q.head<2>());
        if (floor.size() > 2048) {history_.clear(); return;}
        continue;
      }
      current.lower.push_back((rotation * p + origin).head<2>());
      if (current.lower.size() > 2048) {
        history_.clear();
        return;
      }
    }

    // Allow for the 2 cm spread of a single low burst across the old
    // 14 cm boundary. This only applies with a conflicting lower surface.
    constexpr double burst_top = .16;
    struct Candidate {std::size_t index; bool alternating; bool isolated;};
    std::vector<Candidate> candidates;
    std::vector<Eigen::Vector3d> higher;
    std::vector<Eigen::Vector3d> raised;
    for (std::size_t i = 0; i < obstacles.size(); ++i) {
      const auto & xyz = obstacles[i];
      const Eigen::Vector3d p(xyz[0], xyz[1], xyz[2]);
      const Eigen::Vector3d q = planar * p;
      if (q.x() < .12 || q.x() > 1.08 || std::abs(q.y()) > .42) {continue;}
      const double h = ground.height(p);
      raised.push_back(q);
      if (h > .12) {higher.push_back({q.x(), q.y(), h});}
      if (h >= threshold - 1.e-6 && h <= .18 && q.x() >= .19 &&
        q.x() <= 1. && std::abs(q.y()) <= .35)
      {
        const Eigen::Vector3d world = rotation * p + origin;
        const bool alternating = h <= burst_top && hasLowerSurface(world.head<2>(), current);
        if (alternating || (h <= .12 && q.x() > .38 + .15 && std::abs(q.y()) <= .275)) {
          candidates.push_back({i, alternating, false});
        } else if (floor.size() >= 6 && std::abs(q.y()) <= .275) {
          candidates.push_back({i, false, true});
        }
        current.points.push_back(world);
      }
      // Bound the work on dense scenes. Preserve all positives on overload.
      if (current.points.size() > 512 || raised.size() > 1024 || higher.size() > 512) {
        history_.clear();
        return;
      }
    }

    std::vector<bool> pending(obstacles.size(), false);
    for (const auto & candidate : candidates) {
      const auto & xyz = obstacles[candidate.index];
      const Eigen::Vector3d p(xyz[0], xyz[1], xyz[2]);
      const Eigen::Vector3d q = planar * p;
      // A single L1 hit can sit 16 cm above a densely observed floor.
      // Never defer a supported post or a cluster on this evidence alone.
      if (candidate.isolated) {
        if (!denseFloorBelow(q.head<2>(), floor) ||
          std::any_of(raised.begin(), raised.end(), [&](const Eigen::Vector3d & other) {
            return (q-other).head<2>().squaredNorm() <= .07*.07 &&
                   (q-other).squaredNorm() > 1.e-8;
          })) {continue;}
      }
      // XY overlap alone does not connect a detached high echo to a low
      // patch. Keep the high echo itself. A nearby vertical continuation
      // (e.g. the foot of a post) still admits the low points immediately.
      const double support_height = candidate.alternating ? burst_top : .12;
      const double h = ground.height(p);
      if (!candidate.isolated && std::any_of(higher.begin(), higher.end(),
        [&](const Eigen::Vector3d & other) {
          return other.z() > support_height && other.z() <= h + .10 &&
                 (q - other).head<2>().squaredNorm() <= .07 * .07;
        })) {continue;}
      const Eigen::Vector3d world = rotation * p + origin;
      int matches = 0;
      for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        const bool hit = std::any_of(it->points.begin(), it->points.end(),
          [&](const Eigen::Vector3d & prior) {
            return (world - prior).squaredNorm() <= .04 * .04;
          });
        if (!hit && candidate.alternating) {break;}
        if (hit && ++matches == 2) {break;}
      }
      // For an isolated return, one independent repeat is enough. The
      // immediate safety and planning scans have already been populated.
      pending[candidate.index] = matches < (candidate.isolated ? 1 : 2);
    }
    // With conflicting surface measurements require three consecutive hits.
    // Elsewhere the original three-of-four rule tolerates a missed scan.
    history_.push_back(std::move(current));
    if (history_.size() > 3) {history_.pop_front();}
    std::size_t kept = 0;
    for (std::size_t i = 0; i < obstacles.size(); ++i) {
      if (!pending[i]) {obstacles[kept++] = obstacles[i];}
    }
    obstacles.resize(kept);
  }
private:
  struct Frame
  {
    double stamp;
    std::vector<Eigen::Vector3d> points;
    std::vector<Eigen::Vector2d> lower;
  };

  static bool denseFloorBelow(
    const Eigen::Vector2d & xy, const std::vector<Eigen::Vector2d> & floor)
  {
    // Count distinct 1 cm patches, not repeated packets at one position.
    // Use one memory-cell radius in the level frame, including on slopes.
    std::array<bool, 121> cells{};
    int count = 0;
    for (const auto & p : floor) {
      const Eigen::Vector2d delta = p - xy;
      if (delta.squaredNorm() > .05 * .05) {continue;}
      const int x = std::clamp(static_cast<int>(std::floor(delta.x() * 100.)), -5, 5);
      const int y = std::clamp(static_cast<int>(std::floor(delta.y() * 100.)), -5, 5);
      auto & seen = cells[(x + 5) * 11 + y + 5];
      if (!seen && ++count >= 6) {return true;}
      seen = true;
    }
    return false;
  }

  bool hasLowerSurface(const Eigen::Vector2d & xy, const Frame & current) const
  {
    // A restart can land on the first of two consecutive high sweeps.
    // Until two prior scans exist, look for the surrounding raised patch.
    // Once primed, require local evidence within about one memory cell.
    const double radius = history_.size() < 2 ? .18 : .055;
    int count = 0;
    const auto supported = [&](const Frame & frame) {
        for (const auto & p : frame.lower) {
          if ((xy - p).squaredNorm() <= radius * radius && ++count >= 3) {return true;}
        }
        return false;
      };
    if (supported(current)) {return true;}
    return std::any_of(history_.rbegin(), history_.rend(), supported);
  }

  std::deque<Frame> history_;
  Eigen::Vector3d origin_{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d rotation_{Eigen::Matrix3d::Identity()};
};
}  // namespace pointcloud_to_laserscan
#endif
