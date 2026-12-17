// Copyright 2026 Go2 Navigation Contributors
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "gtest/gtest.h"
#include "go2_navigation/costmap_geometry.hpp"
#include "nav2_costmap_2d/footprint_collision_checker.hpp"

using go2_navigation::ObstaclePoint;

namespace
{
std::vector<ObstaclePoint> walls(double width, double heading = 0.0, double start = 0.0)
{
  std::vector<ObstaclePoint> points;
  for (double x = start; x < 1.6; x += 0.04) {
    for (double y : {-width / 2.0, width / 2.0}) {
      points.push_back({std::cos(heading) * x - std::sin(heading) * y,
          std::sin(heading) * x + std::cos(heading) * y, 0.0});
    }
  }
  return points;
}
}

TEST(MotionGeometry, PointFootprintChecksTheCentreWithoutAnImplicitBodyOrPadding)
{
  std::vector<geometry_msgs::msg::Point> point(4);
  const auto extents = go2_navigation::footprint_half_extents(point);
  EXPECT_DOUBLE_EQ(extents.first, 0.0);
  EXPECT_DOUBLE_EQ(extents.second, 0.0);
  nav2_costmap_2d::Costmap2D map(100, 100, 0.04, -2.0, -2.0, 0);
  nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> checker(&map);
  // A physical-body corner obstacle must not enlarge the point planning model.
  map.setCost(59, 54, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_DOUBLE_EQ(checker.footprintCostAtPose(0., 0., 1.2, point), 0.);
  map.setCost(50, 50, 100);
  EXPECT_DOUBLE_EQ(checker.footprintCostAtPose(0., 0., 1.2, point), 100.);
  map.setCost(50, 50, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_GE(checker.footprintCostAtPose(0., 0., 1.2, point), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_THROW(go2_navigation::footprint_half_extents({}), std::runtime_error);
  point[0].x = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(go2_navigation::footprint_half_extents(point), std::runtime_error);
}

TEST(MotionGeometry, CloseWallsPreserveAStableStraightGaitAndBoundYawBeforeScaling)
{
  const auto limits = go2_navigation::clearance_limits(walls(0.70), 0.45, 0.27);
  EXPECT_GE(limits.linear, 0.22);
  EXPECT_DOUBLE_EQ(limits.linear, 0.40);
  EXPECT_DOUBLE_EQ(limits.angular, 0.70);
  // The previously accepted command would fall below gait after yaw scaling.
  EXPECT_LT(0.26 * limits.angular / 1.0, 0.22);
  const auto open = go2_navigation::clearance_limits({}, 0.45, 0.27);
  EXPECT_DOUBLE_EQ(open.linear, 0.90);
  EXPECT_DOUBLE_EQ(open.angular, 1.55);
  const auto moderate = go2_navigation::clearance_limits({{0.2, 0.47}}, 0.45, 0.27);
  EXPECT_GT(moderate.linear, .40);
  const auto turn = go2_navigation::clearance_limits({{0.62, 0.}}, .45, .27, true);
  EXPECT_GT(turn.angular, .75);
}

TEST(MotionGeometry, CruisePreferenceOnlyPenalizesUnnecessarilySlowOpenSpaceCandidates)
{
  EXPECT_DOUBLE_EQ(go2_navigation::cruise_speed_cost(.26, .26, .65), 0.);
  EXPECT_DOUBLE_EQ(go2_navigation::cruise_speed_cost(.70, .80, .65), 0.);
  EXPECT_GT(go2_navigation::cruise_speed_cost(.22, .80, .65),
    go2_navigation::cruise_speed_cost(.55, .80, .65));
  EXPECT_GT(go2_navigation::cruise_speed_cost(0., .26, .65),
    go2_navigation::cruise_speed_cost(.26, .26, .65));
}

TEST(MotionGeometry, PassedObstacleDoesNotCapForwardDepartureButPivotStillUsesWholeBody)
{
  const std::vector<ObstaclePoint> passed{{-.20,.20}};
  EXPECT_DOUBLE_EQ(go2_navigation::clearance_limits(passed,.38,.175).linear,.90);
  EXPECT_DOUBLE_EQ(go2_navigation::clearance_limits(passed,.38,.175,true).angular,.70);
  EXPECT_DOUBLE_EQ(go2_navigation::clearance_limits({{.20,.20}},.38,.175).linear,.40);
}

TEST(MotionGeometry, WalkingReplansDoNotForceAlignmentButStoppedAndNarrowPassesStillAlign)
{
  using go2_navigation::continue_walking_alignment;
  EXPECT_TRUE(continue_walking_alignment(.55, .65, .05, .70, .95, false));
  EXPECT_FALSE(continue_walking_alignment(.0, .65, .05, .70, .95, false));
  EXPECT_FALSE(continue_walking_alignment(.55, .0, .05, .70, .95, false));
  EXPECT_FALSE(continue_walking_alignment(.55, .65, .40, .70, .95, false));
  EXPECT_FALSE(continue_walking_alignment(.55, .65, .05, 1.2, .95, false));
  EXPECT_FALSE(continue_walking_alignment(.55, .65, .05, .70, .95, true));
}

TEST(MotionGeometry, SeventyCentimetreCorridorFitsAlignedButNotAtTenDegrees)
{
  const auto corridor = go2_navigation::detect_corridor(walls(0.70), 0.0);
  ASSERT_TRUE(corridor.detected);
  EXPECT_NEAR(corridor.width(), 0.70, 1.e-9);
  const auto tolerance = go2_navigation::corridor_heading_tolerance(corridor, 0.45, 0.27);
  EXPECT_GT(tolerance, 0.05);
  EXPECT_LT(tolerance, 10.0 * M_PI / 180.0);
  EXPECT_NEAR(0.54 * std::cos(tolerance) + 0.90 * std::sin(tolerance), 0.66, 1.e-8);
}

TEST(MotionGeometry, FindsAnEntranceAheadInRotatedCoordinates)
{
  const auto corridor = go2_navigation::detect_corridor(walls(0.72, 0.2, 0.65), 0.2);
  ASSERT_TRUE(corridor.detected);
  EXPECT_GE(corridor.start, 0.4);
  EXPECT_NEAR(corridor.width(), 0.72, 1.e-8);
  EXPECT_GE(corridor.end - corridor.start, 0.60 - 1.e-9);
}

TEST(MotionGeometry, RequiresTwoSupportedWallsAndRejectsDivergence)
{
  auto points = walls(0.70);
  points.erase(std::remove_if(points.begin(), points.end(),
      [](const auto & p) {return p.y < 0.0;}), points.end());
  EXPECT_FALSE(go2_navigation::detect_corridor(points, 0.0).detected);
  EXPECT_FALSE(go2_navigation::detect_corridor({{0.4, 0.35}, {0.4, -0.35}}, 0.0).detected);
  EXPECT_FALSE(go2_navigation::detect_corridor(walls(2.0), 0.0).detected);
  for (auto & p : points) {p.y += p.x;}
  for (double x = 0.0; x < 1.6; x += 0.04) {points.push_back({x, -0.35 - x});}
  EXPECT_FALSE(go2_navigation::detect_corridor(points, 0.0).detected);
}

TEST(MotionGeometry, LateralOffsetAndInsufficientWidthCannotCreateFalseHeadingRoom)
{
  auto corridor = go2_navigation::detect_corridor(walls(0.70), 0.0);
  const auto centered = go2_navigation::corridor_heading_tolerance(corridor, 0.45, 0.27);
  corridor.left -= 0.04; corridor.right -= 0.04;
  EXPECT_LT(go2_navigation::corridor_heading_tolerance(corridor, 0.45, 0.27), centered);
  corridor = go2_navigation::detect_corridor(walls(0.54), 0.0);
  EXPECT_DOUBLE_EQ(go2_navigation::corridor_heading_tolerance(corridor, 0.45, 0.27), 0.0);
}

TEST(MotionGeometry, SoftInflationDoesNotCountAsASecondPhysicalWall)
{
  nav2_costmap_2d::Costmap2D map(100, 100, 0.04, -2.0, -2.0, 0);
  // A cost of 252 is a strong preference, not a lethal cell.
  for (unsigned int x = 10; x < 90; ++x) {map.setCost(x, 58, 252); map.setCost(x, 41, 252);}
  EXPECT_TRUE(go2_navigation::local_obstacles(map, 0.0, 0.0, 0.0, false).empty());
  for (unsigned int x = 50; x < 90; ++x) {map.setCost(x, 58, 254); map.setCost(x, 41, 254);}
  const auto points = go2_navigation::local_obstacles(map, 0.0, 0.0, 0.0, false);
  ASSERT_FALSE(points.empty());
  const auto corridor = go2_navigation::detect_corridor(points, 0.0);
  ASSERT_TRUE(corridor.detected);
  EXPECT_GT(corridor.width(), 0.54);
  map.setCost(50, 50, 255);
  EXPECT_EQ(go2_navigation::local_obstacles(map, 0.0, 0.0, 0.0, true).size(), points.size() + 1);
}

TEST(MotionGeometry, ArcHandoverSurvivesReplansAndReleasesOnChangedRouteOrAlignment)
{
  go2_navigation::AlignmentHandoff handoff;
  handoff.blocked(1.2);
  for (int i = 0; i < 20; ++i) {EXPECT_TRUE(handoff.tracking(1.21, 1.0, 0.28));}
  EXPECT_FALSE(handoff.tracking(1.21, 0.2, 0.28));
  handoff.blocked(1.2);
  EXPECT_FALSE(handoff.tracking(1.8, 1.0, 0.28));
  handoff.blocked(1.2); handoff.reset();
  EXPECT_FALSE(handoff.tracking(1.2, 1.0, 0.28));
}

TEST(MotionGeometry, ContinuityPrefersAStableSideWithoutForbiddingTheOtherSide)
{
  const double same = go2_navigation::continuity_cost(0.26, 0.0, 0.58, 0.26, 0.0, 0.60);
  const double opposite = go2_navigation::continuity_cost(0.26, 0.0, -0.58, 0.26, 0.0, 0.60);
  EXPECT_LT(same, opposite);
  EXPECT_TRUE(std::isfinite(opposite));
  const auto pivot = go2_navigation::continuity_cost(0.0, 0.0, 0.60, 0.26, 0.0, 0.60);
  const auto walking = go2_navigation::continuity_cost(0.26, 0.0, 0.20, 0.26, 0.0, 0.60);
  EXPECT_LT(walking, pivot);
  EXPECT_TRUE(std::isfinite(pivot));
}

TEST(MotionGeometry, AnImpassableDoorOnlyBlocksAPathThatActuallyEntersIt)
{
  const auto corridor = go2_navigation::detect_corridor(walls(0.50, 0.0, 0.6), 0.0);
  ASSERT_TRUE(corridor.detected);
  EXPECT_TRUE(go2_navigation::path_enters_corridor(corridor, {{0.0, 0.0}, {1.0, 0.0}}));
  EXPECT_FALSE(go2_navigation::path_enters_corridor(corridor, {{0.0, 0.0}, {0.3, 0.0}}));
  EXPECT_FALSE(go2_navigation::path_enters_corridor(corridor, {{0.0, 0.0}, {1.0, 0.8}}));
}

TEST(MotionGeometry, CentersInNarrowPassageDespiteQuantizedPathHeading)
{
  using go2_navigation::ObstaclePoint;
  auto points = walls(.50, 0.0, 0.0);
  for (auto & point : points) {point.y += .035;}
  const auto corridor = go2_navigation::detect_path_corridor(points, .20, .70);
  ASSERT_TRUE(corridor.detected);
  EXPECT_NEAR(corridor.heading, 0., .03);
  EXPECT_NEAR(corridor.width(), .50, .015);
  EXPECT_GT(go2_navigation::corridor_center_yaw(corridor, .24, .65), 0.0);
  EXPECT_FALSE(go2_navigation::detect_path_corridor(
    std::vector<ObstaclePoint>{{.5, .23}, {.9, .23}, {1.3, .23}}, .0, .70).detected);
}

TEST(MotionGeometry, PureTurnCommitmentPreventsImmediateReversalButAllowsTranslation)
{
  go2_navigation::PureTurnCommitment turn;
  turn.record(0.,0.,.56,10.,2.);
  EXPECT_TRUE(turn.permits(0.,0.,.56,10.1,true));
  EXPECT_FALSE(turn.permits(0.,0.,-.56,10.1,true));
  EXPECT_TRUE(turn.permits(.22,0.,-.56,10.1,true));
  EXPECT_TRUE(turn.permits(0.,0.,0.,10.1,true));
}

TEST(MotionGeometry, PureTurnCommitmentImmediatelyYieldsWhenOldSideIsBlocked)
{
  go2_navigation::PureTurnCommitment turn;
  turn.record(0.,0.,-.56,10.,2.);
  EXPECT_TRUE(turn.permits(0.,0.,.56,10.01,false));
}

TEST(MotionGeometry, PureTurnCommitmentIsBoundedAndDoesNotExtendOnEveryCycle)
{
  go2_navigation::PureTurnCommitment turn;
  turn.record(0.,0.,.56,10.,2.);
  for (int i=1;i<40;++i) {
    const double now=10.+i*.05;
    turn.record(0.,0.,.56,now,2.);
    EXPECT_FALSE(turn.permits(0.,0.,-.56,now,true));
  }
  EXPECT_TRUE(turn.permits(0.,0.,-.56,12.01,true));
}

TEST(MotionGeometry, MeasuredTurnProgressRenewsCommitmentAndAStalledTurnMustYield)
{
  go2_navigation::PureTurnCommitment commitment;
  go2_navigation::PureTurnProgress progress;
  commitment.record(0.,0.,.65,10.,2.);
  progress.record(0.,0.,.65,0.,10.);
  for (int i=1;i<=70;++i) {
    const double now=10.+i*.05,yaw=.65*(now-10.);
    progress.observe(yaw,now);
    if (progress.progressed()) {commitment.observed_progress(now,2.);}
    progress.record(0.,0.,.65,yaw,now);
    EXPECT_FALSE(progress.stalled());
    EXPECT_FALSE(commitment.permits(0.,0.,-.65,now,true));
  }
  progress.reset();progress.record(0.,0.,.65,0.,20.);
  for (int i=1;i<=27;++i) {
    progress.observe(i%2?.01:-.01,20.+i*.05);
    progress.record(0.,0.,.65,0.,20.+i*.05);
  }
  EXPECT_TRUE(progress.stalled());
  EXPECT_FALSE(progress.permits(0.,0.,.65));
  EXPECT_TRUE(progress.permits(0.,0.,-.65));
  EXPECT_TRUE(progress.permits(.24,0.,.2));
}

TEST(MotionGeometry, PureTurnCommitmentReleasesOnGoalChangeOrWalking)
{
  go2_navigation::PureTurnCommitment turn;
  turn.record(0.,0.,.56,10.,2.);turn.reset();
  EXPECT_TRUE(turn.permits(0.,0.,-.56,10.01,true));
  turn.record(0.,0.,.56,10.,2.);turn.record(.22,0.,0.,10.01,2.);
  EXPECT_TRUE(turn.permits(0.,0.,-.56,10.02,true));
}

TEST(MotionGeometry, WallQuantizationDoesNotInduceAlternatingSteering)
{
  for (double offset : {-.014, 0., .014}) {
    for (double heading : {-.024, 0., .024}) {
      go2_navigation::Corridor corridor{true, heading, .25+offset, -.25+offset, 0., 1.6};
      EXPECT_DOUBLE_EQ(go2_navigation::corridor_center_yaw(corridor,.26,.60),0.);
    }
  }
  go2_navigation::Corridor displaced{true, .08, .29, -.21, 0., 1.6};
  EXPECT_GT(go2_navigation::corridor_center_yaw(displaced,.26,.60),.02);
}

TEST(MotionGeometry, WalkingContinuityBoundsAccelerationAndYawWithoutHoldingStops)
{
  const auto command=go2_navigation::continuous_walking_command(.8,-.4,.4,.3,.05);
  EXPECT_NEAR(command.linear,.4425,1.e-9);
  EXPECT_NEAR(command.angular,.26,1.e-9);
  const auto stop=go2_navigation::continuous_walking_command(0.,0.,.4,.3,.05);
  EXPECT_DOUBLE_EQ(stop.linear,0.);EXPECT_DOUBLE_EQ(stop.angular,0.);
  const auto pivot=go2_navigation::continuous_walking_command(0.,-.7,.4,.3,.05);
  EXPECT_DOUBLE_EQ(pivot.angular,-.7);
  const auto stale=go2_navigation::continuous_walking_command(.8,-.4,.4,.3,.20);
  EXPECT_DOUBLE_EQ(stale.linear,.8);EXPECT_DOUBLE_EQ(stale.angular,-.4);
}

TEST(MotionGeometry, ReverseNeedsFiniteRearCoverageBeyondTheWholeRetreat)
{
  std::vector<ObstaclePoint> rear;
  for (double angle=-.7;angle<=.7;angle+=.02) {
    rear.push_back({-2.,2.*std::tan(angle)});
  }
  EXPECT_TRUE(go2_navigation::reverse_space_observed(rear,.38,.175,.8));
  EXPECT_FALSE(go2_navigation::reverse_space_observed({},.38,.175,.15));
  EXPECT_FALSE(go2_navigation::reverse_space_observed({{-2.,0.}},.38,.175,.15));
  auto missing=rear;
  missing.erase(std::remove_if(missing.begin(),missing.end(),[](const auto & p){
      return std::abs(std::atan2(p.y,-p.x))<.15;
    }),missing.end());
  EXPECT_FALSE(go2_navigation::reverse_space_observed(missing,.38,.175,.15));
  for (auto & p:rear) {p.x*=.3;p.y*=.3;}
  EXPECT_TRUE(go2_navigation::reverse_space_observed(rear,.38,.175,.15));
  EXPECT_FALSE(go2_navigation::reverse_space_observed(rear,.38,.175,.8));
}

TEST(MotionGeometry, SoftCautionPreservesCloseLimitsAndExtendsOpenCruise)
{
  const double gaps[]{.05,.10,.15,.20,.25,.30,.35,.50,.55};
  const double speeds[]{.40,.40,.48,.56,.64,.72,.80,.875,.90};
  for (std::size_t i=0;i<std::size(gaps);++i) {
    const auto limit=go2_navigation::clearance_limits({{.20,.175+gaps[i]}},.38,.175);
    EXPECT_NEAR(limit.linear,speeds[i],1.e-9);
    EXPECT_GE(limit.angular,.70);EXPECT_LE(limit.angular,1.55);
  }
  for (const double gap : {.20, .30, .40}) {
    const auto limit = go2_navigation::clearance_limits(
      {{std::hypot(.38, .175) + gap, 0.}}, .38, .175, true);
    EXPECT_NEAR(limit.angular, 1.4 + .75 * (gap - .20), 1.e-9);
  }
}

TEST(MotionGeometry, StraightPassReleasesOnlyForwardCautionForDistantSides)
{
  using go2_navigation::anticipated_clearance_limits;
  for (const double sign : {-1., 1.}) {
    const std::vector<ObstaclePoint> side{{.20, sign*.575}};
    const auto pass = anticipated_clearance_limits(side, .30, .175, .5, 0., 0.);
    const auto stopped = anticipated_clearance_limits(side, .30, .175, 0., 0., 0.);
    EXPECT_NEAR(pass.linear, .90, 1.e-9);
    EXPECT_NEAR(stopped.linear, .825, 1.e-9);
    EXPECT_DOUBLE_EQ(pass.angular, stopped.angular);
    EXPECT_NEAR(anticipated_clearance_limits(side, .30, .175, .5, 0., sign*.4).linear,
      .825, .025);
    EXPECT_NEAR(anticipated_clearance_limits({{.2, sign*.375}}, .30, .175, .5, 0., 0.).linear,
      .56, 1.e-9);
    EXPECT_NEAR(anticipated_clearance_limits({side[0], {.65, 0.}}, .30, .175, .5, 0., 0.).linear,
      .4, 1.e-9);
  }
}

TEST(MotionGeometry, CautionPreviewsEntryAndSlewsOnlyWhileFeedbackIsFresh)
{
  using namespace go2_navigation;
  const std::vector<ObstaclePoint> ahead{{1.,.25},{1.,-.25}};
  EXPECT_DOUBLE_EQ(clearance_limits(ahead,.38,.175).linear,.9);
  const auto preview=anticipated_clearance_limits(ahead,.38,.175,.8,0.,0.);
  EXPECT_LT(preview.linear,.55);EXPECT_GE(preview.linear,.4);
  EXPECT_DOUBLE_EQ(anticipated_clearance_limits({{-.2,.25}},.38,.175,.8,0.,0.).linear,.9);
  SmoothCautionLimits caution;
  EXPECT_DOUBLE_EQ(caution.update({.8,1.4},1.,.8,1.4).linear,.8);
  auto value=caution.update({.4,.7},1.05,.8,1.4);
  EXPECT_NEAR(value.linear,.77,1.e-9);EXPECT_NEAR(value.angular,1.34,1.e-9);
  for (int i=2;i<=20;++i) {
    const auto next=caution.update({.4,.7},1.+i*.05,value.linear,value.angular);
    EXPECT_GE(next.linear,value.linear-.0300001);EXPECT_GE(next.linear,.4);
    EXPECT_LE(next.linear,value.linear);value=next;
  }
  EXPECT_DOUBLE_EQ(value.linear,.4);
  EXPECT_NEAR(caution.update({.8,1.4},2.05,.4,.7).linear,.4225,1.e-9);
  EXPECT_DOUBLE_EQ(caution.update({.4,.7},3.,.8,1.4).linear,.4);
  EXPECT_DOUBLE_EQ(caution.update({.4,.7},3.05,0.,0.).linear,.4);
  EXPECT_DOUBLE_EQ(caution.update({.4,.7},3.1,.8,1.4,false).linear,.4);
}

TEST(MotionGeometry, ShortArcRampsOnlyEstablishedForwardMotionAndNeverCarriesWrongYaw)
{
  using go2_navigation::short_arc_preference;
  const auto ramp = short_arc_preference(.50, .6, .32, .2, .05, .22);
  EXPECT_NEAR(ramp.linear, .3625, 1.e-6);
  EXPECT_NEAR(ramp.angular, .6 * .3625 / .50 - .06, 1.e-6);
  const auto slower = short_arc_preference(.24, -.1, .50, .4, .05, .22);
  EXPECT_DOUBLE_EQ(slower.linear, .24);
  EXPECT_NEAR(slower.angular, -.04, 1.e-6);
  EXPECT_DOUBLE_EQ(short_arc_preference(.4, 0., .4, .6, .05, .22).angular, 0.);
  EXPECT_DOUBLE_EQ(short_arc_preference(0., 0., .4, .6, .05, .22).linear, 0.);
  EXPECT_DOUBLE_EQ(short_arc_preference(.5, .6, .32, .2, .25, .22).linear, .5);
  EXPECT_DOUBLE_EQ(short_arc_preference(.5, .6, -.32, .2, .05, .22).angular, .6);
}

TEST(MotionGeometry, TrackingEasesCruiseAndDoesNotDelayPivotsOrStops)
{
  using go2_navigation::tracking_preference;
  auto step = tracking_preference(.8, .06, .4, 0., .05, .22);
  EXPECT_NEAR(step.linear, .43, 1.e-6);
  EXPECT_LT(std::abs(step.angular), .02);
  auto bend = tracking_preference(.4, -.50, .4, .30, .05, .22);
  EXPECT_LE(bend.angular, -.40);
  EXPECT_DOUBLE_EQ(tracking_preference(0., .70, .4, .3, .05, .22).angular, .70);
  EXPECT_DOUBLE_EQ(tracking_preference(0., 0., .4, .3, .05, .22).linear, 0.);
  EXPECT_DOUBLE_EQ(tracking_preference(.8, .2, .4, .3, .30, .22).linear, .8);
}
