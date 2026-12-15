// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__TURN_RECOVERY_SEARCH_HPP_
#define GO2_NAVIGATION__TURN_RECOVERY_SEARCH_HPP_
#include <algorithm>
#include <cmath>
#include <vector>
#include <set>
#include <tuple>
#include <chrono>

namespace go2_navigation
{
struct RecoveryPose {double x{0.},y{0.},yaw{0.};};
struct RecoveryMotion {double speed,yaw_rate,duration;};
inline RecoveryPose recovery_endpoint(RecoveryPose p,const RecoveryMotion & motion)
{
  const double angle=motion.yaw_rate*motion.duration;
  const double dx=std::abs(motion.yaw_rate)<1.e-6 ? motion.speed*motion.duration :
    motion.speed*std::sin(angle)/motion.yaw_rate;
  const double dy=std::abs(motion.yaw_rate)<1.e-6 ? 0. :
    motion.speed*(1.-std::cos(angle))/motion.yaw_rate;
  return {p.x+std::cos(p.yaw)*dx-std::sin(p.yaw)*dy,
    p.y+std::sin(p.yaw)*dx+std::cos(p.yaw)*dy,p.yaw+angle};
}

// A small local search, never a global replan. Every edge and final pivot is
// checked by the caller against current observations and the costmap. Only a
// complete escape is returned; a promising but unfinished branch cannot move.
template<class EdgeCheck,class FinishCheck>
std::vector<RecoveryMotion> search_turn_recovery(
  double turn,EdgeCheck edge_clear,FinishCheck finish_clear,double budget_ms=12.)
{
  struct Branch {RecoveryPose pose;std::vector<RecoveryMotion> path;double cost,travel;};
  std::vector<Branch> beam{{{}, {},0.,0.}};
  std::set<std::tuple<int,int,int>> seen{{0,0,0}};
  const auto started=std::chrono::steady_clock::now();
  std::vector<RecoveryMotion> actions;
  for (const double speed:{.24,-.24}) {
    for (const double yaw:{0.,.45,-.45,.70,-.70}) {
      if (speed<0. && yaw!=0.) {continue;}
      for (const double duration:{.5,1.,1.5}) {actions.push_back({speed,yaw,duration});}
    }
  }
  for (const double yaw:{.65,-.65}) {
    for (const double duration:{.5,1.}) {actions.push_back({0.,yaw,duration});}
  }
  for (int depth=0;depth<3;++depth) {
    std::vector<Branch> next;
    for (const auto & branch:beam) {
      for (const auto & motion:actions) {
        if (std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()>budget_ms) {
          return {};
        }
        const auto end=recovery_endpoint(branch.pose,motion);
        const double travel=branch.travel+std::abs(motion.speed)*motion.duration;
        if (travel>1.0 || std::hypot(end.x,end.y)>.85) {continue;}
        // Avoid immediate reversals and repeated pivot oscillations.
        if (!branch.path.empty()) {
          const auto & last=branch.path.back();
          if (last.speed*motion.speed<0. ||
            (last.speed==0. && motion.speed==0. && last.yaw_rate*motion.yaw_rate<0.)) {continue;}
        }
        const auto key=std::make_tuple(static_cast<int>(std::round(end.x/.06)),
          static_cast<int>(std::round(end.y/.06)),static_cast<int>(std::round(end.yaw/.10)));
        if (seen.count(key) || !edge_clear(branch.pose,motion)) {continue;}
        seen.insert(key);
        auto path=branch.path;path.push_back(motion);
        const double cost=branch.cost+std::abs(motion.speed)*motion.duration+
          .15*std::abs(motion.yaw_rate*motion.duration)+.04;
        if (finish_clear(end,std::remainder(turn-end.yaw,2.*M_PI))) {return path;}
        next.push_back({end,std::move(path),cost,travel});
      }
    }
    std::stable_sort(next.begin(),next.end(),[turn](const auto & a,const auto & b) {
      return a.cost+.30*std::abs(std::remainder(turn-a.pose.yaw,2.*M_PI)) <
             b.cost+.30*std::abs(std::remainder(turn-b.pose.yaw,2.*M_PI));
    });
    if (next.size()>12) {next.resize(12);}
    beam=std::move(next);
  }
  return {};
}
}
#endif
