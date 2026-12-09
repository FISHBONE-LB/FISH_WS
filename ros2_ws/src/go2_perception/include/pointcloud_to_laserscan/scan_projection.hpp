#ifndef POINTCLOUD_TO_LASERSCAN__SCAN_PROJECTION_HPP_
#define POINTCLOUD_TO_LASERSCAN__SCAN_PROJECTION_HPP_
#include <cmath>
#include <algorithm>
#include <Eigen/Geometry>
namespace pointcloud_to_laserscan
{
inline bool own_body_return(double x,double y,double front_boundary)
{
  // Preserve the established rear/side mask. Extending to a forward-mounted
  // sensor only excludes the central chassis, not real obstacles at its sides.
  return (x>-.40 && x<std::min(.19,front_boundary) && std::abs(y)<.24) ||
         (x>=.19 && x<front_boundary && std::abs(y)<.15);
}

// Positive XYZ remains in the physical body frame. Only the 2-D scan uses
// Nav2's yaw-only frame, so scan cells and full-pose terrain/memory coincide.
inline Eigen::Matrix3d planar_from_body(const Eigen::Matrix3d & world_from_body)
{
  const double yaw=std::atan2(world_from_body(1,0),world_from_body(0,0));
  return Eigen::AngleAxisd(-yaw,Eigen::Vector3d::UnitZ()).toRotationMatrix()*world_from_body;
}
}
#endif
