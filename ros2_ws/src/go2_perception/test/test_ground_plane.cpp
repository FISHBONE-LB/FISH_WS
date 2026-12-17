#include "gtest/gtest.h"
#include "pointcloud_to_laserscan/ground_plane.hpp"
#include "pointcloud_to_laserscan/scan_projection.hpp"
#include "pointcloud_to_laserscan/low_return_confirmation.hpp"

using pointcloud_to_laserscan::estimate_ground;
using pointcloud_to_laserscan::GroundPlane;
using pointcloud_to_laserscan::GroundTracker;

namespace
{
using Points=std::vector<Eigen::Vector3d>;
std::vector<bool> confirm(pointcloud_to_laserscan::LowReturnConfirmation & gate,
  const Points & points,double stamp,bool valid=true,
  const Eigen::Matrix3d & rotation=Eigen::Matrix3d::Identity(),
  const Eigen::Vector3d & translation=Eigen::Vector3d::Zero())
{
  const GroundPlane floor{rotation.transpose()*Eigen::Vector3d::UnitZ(),
    .32+translation.z(),true};
  return gate.keep(points,floor,.10,stamp,rotation,translation,valid);
}
}

TEST(LowReturnConfirmation, IsolatedNoiseDoesNotEnterObstacleMemory)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  EXPECT_FALSE(confirm(gate,{{.65,0.,-.215}},1.)[0]);
  EXPECT_FALSE(confirm(gate,{{.65,.15,-.215}},1.065)[0]);
  // A small real obstacle is retained on the next distinct scan.
  EXPECT_TRUE(confirm(gate,{{.65,.15,-.215}},1.13)[0]);
  EXPECT_TRUE(confirm(gate,{{.65,.15,-.215}},1.195)[0]);
}

TEST(LowReturnConfirmation, ConnectedLowObjectsAndHigherObjectsAreImmediate)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  auto kept=confirm(gate,{{.65,0.,-.215},{.65,.025,-.215},{.65,.05,-.215},
    {.8,-.3,-.19},{1.3,0.,-.215},{.5,0.,-.215},{0.,.30,-.215}},1.);
  for(bool value:kept) {EXPECT_TRUE(value);}
}

TEST(LowReturnConfirmation, DuplicateReturnsCannotManufactureSpatialSupport)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  auto kept=confirm(gate,Points(100,Eigen::Vector3d(.65,0.,-.215)),1.);
  for(bool value:kept) {EXPECT_FALSE(value);}
}

TEST(LowReturnConfirmation, GroundIsUnmodifiedAndNoDataInventsNoPoints)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  EXPECT_TRUE(confirm(gate,{},1.).empty());
  const Points input{{.65,0.,-.32},{.65,.2,-.25},{.65,-.2,-.215}};
  const Points original=input;
  auto kept=confirm(gate,input,1.065);
  EXPECT_TRUE(kept[0]);EXPECT_TRUE(kept[1]);EXPECT_FALSE(kept[2]);
  EXPECT_EQ(input,original);
}

TEST(LowReturnConfirmation, WorldMatchingSurvivesBodyMovementAndTilt)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  const Eigen::Vector3d point(.7,.2,-.215),shift(.006,.002,.001);
  EXPECT_FALSE(confirm(gate,{point},1.)[0]);
  const Eigen::Matrix3d rotation=(Eigen::AngleAxisd(.005,Eigen::Vector3d::UnitZ())*
    Eigen::AngleAxisd(.003,Eigen::Vector3d::UnitY())).toRotationMatrix();
  EXPECT_TRUE(confirm(gate,{rotation.transpose()*(point-shift)},1.065,true,rotation,shift)[0]);
}

TEST(LowReturnConfirmation, StalePoseGroundAndScanGapsRetainPositiveEvidence)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  const Points point{{.65,0.,-.215}};
  EXPECT_FALSE(confirm(gate,point,1.)[0]);
  EXPECT_TRUE(confirm(gate,point,1.065,false)[0]);
  EXPECT_TRUE(confirm(gate,point,1.13)[0]);  // First frame after reset is immediate.
  EXPECT_TRUE(confirm(gate,point,1.40)[0]);
  EXPECT_TRUE(confirm(gate,point,1.40)[0]);
  EXPECT_TRUE(confirm(gate,point,1.30)[0]);
  gate.reset();
  EXPECT_TRUE(confirm(gate,point,2.)[0]);
}

TEST(LowReturnConfirmation, LocalizationJumpDoesNotHideAnObstacle)
{
  pointcloud_to_laserscan::LowReturnConfirmation gate;
  confirm(gate,{},.935);
  const Points point{{.65,0.,-.215}};
  EXPECT_FALSE(confirm(gate,point,1.)[0]);
  EXPECT_TRUE(confirm(gate,point,1.065,true,Eigen::Matrix3d::Identity(),{.25,0.,0.})[0]);
}

TEST(LowReturnConfirmation, BrakingEnvelopeAdmitsNewLowObstacleDuringFastTravelOrTurn)
{
  const Points point{{.65,0.,-.215}};
  pointcloud_to_laserscan::LowReturnConfirmation travel,turn;
  confirm(travel,{},1.);
  EXPECT_TRUE(confirm(travel,point,1.065,true,Eigen::Matrix3d::Identity(),{.05,0.,0.})[0]);
  confirm(turn,{},1.);
  const Eigen::Matrix3d rotation=Eigen::AngleAxisd(.08,Eigen::Vector3d::UnitZ()).toRotationMatrix();
  EXPECT_TRUE(confirm(turn,point,1.065,true,rotation)[0]);
}

namespace
{
using History = pointcloud_to_laserscan::FrontLowReturnHistory;
using Hits = std::vector<History::Point>;
Hits persistent(History & gate, Hits hits, double stamp, bool valid = true,
  double dx = 0., double age = .06, const Points & samples = {})
{
  gate.filter(hits, GroundPlane{Eigen::Vector3d::UnitZ(), .32, true},
    .10, stamp, Eigen::Matrix3d::Identity(), {dx, 0., 0.}, valid, age, samples);
  return hits;
}
}

TEST(FrontLowReturnHistory, IntermittentClustersAndDuplicatesCannotBecomeLastingObstacles)
{
  History gate;
  const Hits group{{.62f, -.02f, -.215f}, {.63f, 0.f, -.211f}, {.64f, .02f, -.214f}};
  for (int i = 0; i < 70; ++i) {
    auto hits = i % 7 < 2 ? group : Hits{};
    EXPECT_TRUE(persistent(gate, hits, i * .065).empty());
  }
  EXPECT_TRUE(persistent(gate, Hits(80, group.front()), 5.).empty());
  EXPECT_TRUE(persistent(gate, group, 5.).empty());
  EXPECT_TRUE(persistent(gate, group, 5.065).empty());
  EXPECT_EQ(persistent(gate, group, 5.13), group);
}

TEST(FrontLowReturnHistory, AlternatingSurfaceCannotValidateItselfAcrossOneMiss)
{
  History gate;
  const Hits patch{{.44f, 0.f, -.205f}, {.60f, 0.f, -.209f}, {.62f, 0.f, -.19f},
    {.58f, -.31f, -.195f}};
  Points lower;
  for (const auto & p : patch) {
    for (double dy : {-.02, 0., .02}) {lower.emplace_back(p[0], p[1] + dy, -.28);}
  }
  for (int i = 0; i < 30; ++i) {
    const bool low = i % 3 == 0;
    EXPECT_TRUE(persistent(gate, low ? Hits{} : patch, i * .065, true,
      0., .06, low ? lower : Points{}).empty());
  }
  EXPECT_EQ(persistent(gate, patch, 30 * .065, true, 0., .06, lower), patch);
}

TEST(FrontLowReturnHistory, DetachedEchoAndUpperEdgeOfBurstDoNotValidateThePatch)
{
  History gate;
  const Points lower{{.60, -.14, -.28}, {.60, -.12, -.27}, {.60, -.10, -.28}};
  const Hits patch{{.60f, -.11f, -.211f}, {.61f, -.12f, -.19f}, {.60f, -.13f, -.174f}};
  const Hits high{{.60f, -.15f, .055f}};
  Hits both = patch;
  both.push_back(high.front());
  for (int i = 0; i < 4; ++i) {
    const double t = 1. + i * .195;
    EXPECT_EQ(persistent(gate, both, t, true, 0., .06, lower), high);
    EXPECT_TRUE(persistent(gate, patch, t + .065).empty());
    EXPECT_TRUE(persistent(gate, {}, t + .13).empty());
  }
  EXPECT_EQ(persistent(gate, both, 2., true, 0., .06, lower), high);
  EXPECT_EQ(persistent(gate, both, 2.065), high);
  EXPECT_EQ(persistent(gate, both, 2.13), both);
  const Hits post{{.60f, -.11f, -.211f}, {.60f, -.11f, -.14f}, high.front()};
  EXPECT_EQ(persistent(gate, post, 3., true, 0., .06, lower), post);
}

TEST(FrontLowReturnHistory, LowerSurfaceUsesOdometryAndPreservesRealObstacles)
{
  History gate;
  const Points lower{{.49, -.02, -.29}, {.49, 0., -.28}, {.49, .02, -.27}};
  persistent(gate, {}, 1., true, 0., .06, lower);
  EXPECT_TRUE(persistent(gate, {{.41f, 0.f, -.19f}}, 1.065, true, .08).empty());
  EXPECT_TRUE(persistent(gate, {{.39f, 0.f, -.19f}}, 1.13, true, .10).empty());
  const Hits stable{{.37f, 0.f, -.19f}};
  EXPECT_EQ(persistent(gate, stable, 1.195, true, .12), stable);
  const Hits real{{.49f, 0.f, -.215f}, {.50f, 0.f, -.15f}, {.49f, .22f, -.21f}};
  EXPECT_EQ(persistent(gate, real, 2., true, 0., .06, lower), real);
  const Hits near{{.49f, 0.f, -.215f}};
  EXPECT_EQ(persistent(gate, near, 2.065, false, 0., .06, lower), near);
  EXPECT_EQ(persistent(gate, near, 2.13), near);
}

TEST(FrontLowReturnHistory, RestartDuringBurstAndFlatFloorBesideRealObstacle)
{
  History gate;
  const Hits near{{.45f, 0.f, -.19f}};
  const Points raised{{.57, -.02, -.27}, {.57, 0., -.27}, {.57, .02, -.27}};
  EXPECT_TRUE(persistent(gate, near, 1., true, 0., .06, raised).empty());
  EXPECT_TRUE(persistent(gate, near, 1.065).empty());
  EXPECT_EQ(persistent(gate, near, 1.13), near);
  const Points flat{{.45, -.02, -.32}, {.45, 0., -.32}, {.45, .02, -.32}};
  EXPECT_EQ(persistent(gate, near, 2., true, 0., .06, flat), near);
}

TEST(FrontLowReturnHistory, PersistentLowObjectSurvivesOneMissAndMovingSensor)
{
  History gate;
  EXPECT_TRUE(persistent(gate, {{.76f, 0.f, -.215f}}, 1.).empty());
  EXPECT_TRUE(persistent(gate, {{.71f, 0.f, -.215f}}, 1.066, true, .05).empty());
  EXPECT_TRUE(persistent(gate, {}, 1.132, true, .10).empty());
  const Hits current{{.61f, 0.f, -.215f}};
  EXPECT_EQ(persistent(gate, current, 1.198, true, .15), current);
  EXPECT_TRUE(persistent(gate, {}, 1.264, true, .20).empty());
}

TEST(FrontLowReturnHistory, IsolatedHighSpeckNeedsDenseFloorAndAnIndependentRepeat)
{
  History gate;
  Points floor;
  for (double x : {.415, .435, .455}) {
    for (double y : {-.02, 0., .02}) {floor.emplace_back(x, y, -.32);}
  }
  const Hits speck{{.435f, 0.f, -.158f}};
  EXPECT_TRUE(persistent(gate, speck, 1., true, 0., .06, floor).empty());
  EXPECT_EQ(persistent(gate, speck, 1.065, true, 0., .06, floor), speck);
  const Hits pole{speck.front(), {.435f, 0.f, -.08f}};
  EXPECT_EQ(persistent(gate, pole, 2., true, 0., .06, floor), pole);
  const Hits tall{{.435f, 0.f, -.11f}};
  EXPECT_EQ(persistent(gate, tall, 3., true, 0., .06, floor), tall);
  EXPECT_EQ(persistent(gate, speck, 4., true, 0., .06, Points(30, floor[0])), speck);
  EXPECT_EQ(persistent(gate, speck, 5., false, 0., .06, floor), speck);
}

TEST(FrontLowReturnHistory, KeepsNearBodySidesTallObjectFeetAndDistantPoints)
{
  History gate;
  const Hits real{{.49f, 0.f, -.215f}, {.65f, .50f, -.215f}, {.65f, -.50f, -.215f},
    {.65f, 0.f, -.215f}, {.70f, 0.f, -.19f}, {1.2f, .04f, -.215f}, {-.6f, 0.f, -.215f}};
  EXPECT_EQ(persistent(gate, real, 1.), real);
}

TEST(FrontLowReturnHistory, StalePoseOrGroundNeverDropsPositiveEvidenceOrCarriesOldVotes)
{
  History gate;
  const Hits hits{{.67f, .01f, -.215f}};
  EXPECT_TRUE(persistent(gate, hits, 1.).empty());
  EXPECT_TRUE(persistent(gate, hits, 1.065).empty());
  EXPECT_EQ(persistent(gate, hits, 1.13, false), hits);
  EXPECT_TRUE(persistent(gate, hits, 1.195).empty());
  EXPECT_EQ(persistent(gate, hits, 1.26, true, 0., .5), hits);
  EXPECT_TRUE(persistent(gate, hits, 1.325).empty());
  EXPECT_TRUE(persistent(gate, hits, 1.39).empty());
  EXPECT_TRUE(persistent(gate, hits, 1.68).empty());
  EXPECT_TRUE(persistent(gate, hits, 1.745).empty());
  EXPECT_TRUE(persistent(gate, hits, 1.81, true, .30).empty());
}

TEST(ScanProjection, NativeFrontSelfMaskRetainsActualFrontAndSideObstacles)
{
  using pointcloud_to_laserscan::own_body_return;
  EXPECT_FALSE(own_body_return(.25,0.,.19));  // Old HAP boundary.
  EXPECT_TRUE(own_body_return(.25,0.,.3321600512));
  EXPECT_FALSE(own_body_return(.36,0.,.3321600512));
  EXPECT_FALSE(own_body_return(.25,.18,.3321600512));
  EXPECT_FALSE(own_body_return(.25,-.18,.3321600512));
  EXPECT_TRUE(own_body_return(-.2,.23,.3321600512));
}

TEST(ScanProjection, FullPoseObstacleAndPlanarScanAgreeDuringBodyTilt)
{
  for (double yaw : {-.7,0.,1.2}) {
    const Eigen::Matrix3d rotation=(Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ())*
      Eigen::AngleAxisd(.22,Eigen::Vector3d::UnitY())*
      Eigen::AngleAxisd(-.15,Eigen::Vector3d::UnitX())).toRotationMatrix();
    const Eigen::Vector3d body(1.5,.3,.8);
    const auto scan=pointcloud_to_laserscan::planar_from_body(rotation)*body;
    const Eigen::Vector3d world_scan=Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ())*scan;
    const Eigen::Vector3d world_memory=rotation*body;
    EXPECT_LT((world_scan.head<2>()-world_memory.head<2>()).norm(),1.e-12);
    const Eigen::Vector3d old_scan=Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ())*body;
    EXPECT_GT((old_scan.head<2>()-world_memory.head<2>()).norm(),.10);
  }
}

TEST(GroundPlane, FindsFloorAtDifferentStandingHeightsAndRejectsLowBox)
{
  for (double height : {-0.37, -0.78}) {
    std::vector<Eigen::Vector3d> points;
    for (double x = 0.6; x < 3.0; x += 0.1) {
      for (double y = -1.0; y < 1.0; y += 0.1) {
        points.emplace_back(x, y, height + 0.015 * std::sin(7.0 * x + y));
      }
    }
    for (double y = -0.2; y < 0.2; y += 0.02) {
      for (double z = height + 0.10; z < height + 0.24; z += 0.02) {
        points.emplace_back(1.5, y, z);
      }
    }
    const auto plane = estimate_ground(points);
    ASSERT_TRUE(plane.valid);
    EXPECT_NEAR(plane.height(Eigen::Vector3d(1, 0, height)), 0.0, 0.03);
    EXPECT_GT(plane.height(Eigen::Vector3d(1.5, 0, height + 0.15)), 0.10);
  }
}

TEST(GroundPlane, HandlesTiltWithoutTreatingFloorAsWall)
{
  std::vector<Eigen::Vector3d> points;
  for (double x = 0.6; x < 3.0; x += 0.1) {
    for (double y = -1; y < 1; y += 0.1) {
      points.emplace_back(x, y, -0.70 + 0.1*x + 0.03*y);
    }
  }
  auto plane = estimate_ground(points);
  ASSERT_TRUE(plane.valid);
  EXPECT_NEAR(plane.height(Eigen::Vector3d(2, 0, -0.5)), 0.0, 0.01);
}

TEST(GroundPlane, RejectsVerticalWallSparseAndCollinearEvidence)
{
  std::vector<Eigen::Vector3d> points;
  EXPECT_FALSE(estimate_ground(points).valid);
  for (double y = -1; y < 1; y += 0.05) {
    for (double z = -0.8; z < -0.15; z += 0.03) {points.emplace_back(1, y, z);}
  }
  EXPECT_FALSE(estimate_ground(points).valid);
  points.clear();
  for (int i = 0; i < 100; ++i) {points.emplace_back(0.6 + i*0.01, 0, -0.5);}
  EXPECT_FALSE(estimate_ground(points).valid);
}

TEST(GroundPlane, DenseRaisedReturnsDoNotOutvoteVisibleFloor)
{
  std::vector<Eigen::Vector3d> points;
  for(double x=.6;x<3.;x+=.10) {
    for(double y=-1.;y<1.;y+=.10) {points.emplace_back(x,y,-.37);}
  }
  for(int repeat=0;repeat<8;++repeat) {
    for(double x=1.2;x<2.;x+=.025) {
      for(double y=-.4;y<.4;y+=.025) {points.emplace_back(x,y,-.15);}
    }
  }
  const auto plane=estimate_ground(points);
  ASSERT_TRUE(plane.valid);
  EXPECT_NEAR(plane.height(Eigen::Vector3d(1.,0.,-.37)),0.,.025);
  EXPECT_GT(plane.height(Eigen::Vector3d(1.5,0.,-.15)),.15);
}

TEST(GroundTracker, BootstrapsByConsensusAndRejectsSingleFrameHeightJumps)
{
  GroundTracker tracker;
  GroundPlane floor{{0.,0.,1.},.37,true},wrong{{0.,0.,1.},.13,true};
  EXPECT_FALSE(tracker.observe(wrong,10.).valid);
  EXPECT_FALSE(tracker.observe(floor,10.07).valid);
  EXPECT_FALSE(tracker.observe(floor,10.14).valid);
  EXPECT_TRUE(tracker.observe(floor,10.21).valid);
  EXPECT_TRUE(tracker.observation_supported(10.21));
  EXPECT_DOUBLE_EQ(tracker.observe(wrong,10.28).offset,.37);
  EXPECT_FALSE(tracker.observation_supported(10.28));
  EXPECT_DOUBLE_EQ(tracker.observe(floor,10.35).offset,.37);
}

TEST(GroundTracker, MissingGroundExpiresAndDuplicatesCannotBootstrap)
{
  GroundTracker tracker;
  GroundPlane floor{{0.,0.,1.},.37,true};
  for(int i=0;i<20;++i) {EXPECT_FALSE(tracker.observe(floor,10.).valid);}
  EXPECT_FALSE(tracker.observe(floor,10.07).valid);
  EXPECT_TRUE(tracker.observe(floor,10.14).valid);
  EXPECT_TRUE(tracker.observe(GroundPlane{},10.8).valid);
  EXPECT_FALSE(tracker.observe(GroundPlane{},11.3).valid);
}
TEST(ReferencedGround, BodyPitchAndHeightChangesDoNotInterruptObservedFloor)
{
  pointcloud_to_laserscan::ReferencedGroundTracker tracker;
  GroundPlane world{{0.,0.,1.},0.,true};
  for(int i=0;i<60;++i) {
    const double t=i/15.;
    Eigen::Matrix3d rotation=(Eigen::AngleAxisd(t*1.2,Eigen::Vector3d::UnitZ())*
      Eigen::AngleAxisd(.10*std::sin(t*7.),Eigen::Vector3d::UnitY())*
      Eigen::AngleAxisd(.08*std::cos(t*5.),Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::Vector3d translation(.2*t,0.,.35+.07*std::sin(t*8.));
    auto body=pointcloud_to_laserscan::transform_ground(world,rotation.transpose(),
      -rotation.transpose()*translation);
    std::vector<Eigen::Vector3d> points;
    for(double x=.6;x<3.;x+=.12)for(double y=-1.;y<1.;y+=.12) {
      const double z=-(body.normal.x()*x+body.normal.y()*y+body.offset)/body.normal.z();
      points.emplace_back(x,y,z);
    }
    // A wrong raised-plane fit must not displace the repeatedly measured floor.
    auto candidate=body;
    if(i>=12 && i%4!=0)candidate.offset-=.15;
    const auto result=tracker.observe(candidate,10.+t,points,rotation,translation);
    if(i>=2) {
      ASSERT_TRUE(result.valid);EXPECT_TRUE(tracker.supported());
      EXPECT_NEAR(result.height(points.front()),0.,1.e-8);
    }
  }
}

TEST(ReferencedGround, LaggedAttitudeUsesMeasuredFloorWithoutAdmittingRaisedPlane)
{
  pointcloud_to_laserscan::ReferencedGroundTracker tracker;
  GroundPlane flat{{0.,0.,1.},.35,true};
  const Eigen::Vector3d translation(0.,0.,.35);
  std::vector<Eigen::Vector3d> points;
  for(double x=.6;x<3.;x+=.12)for(double y=-1.;y<1.;y+=.12)points.emplace_back(x,y,-.35);
  for(int i=0;i<3;++i)tracker.observe(flat,10.+i/15.,points,Eigen::Matrix3d::Identity(),translation);
  GroundPlane tilted{{-std::sin(.10),0.,std::cos(.10)},.35,true};
  for(auto & p:points)p.z()=-(tilted.normal.x()*p.x()+tilted.offset)/tilted.normal.z();
  auto result=tracker.observe(tilted,10.2,points,Eigen::Matrix3d::Identity(),translation);
  ASSERT_TRUE(tracker.supported());EXPECT_NEAR(result.height(points.front()),0.,1.e-8);
  for(auto & p:points)p.z()+=.15;
  auto raised=tilted;raised.offset-=.15*tilted.normal.z();
  tracker.observe(raised,10.27,points,Eigen::Matrix3d::Identity(),translation);
  EXPECT_FALSE(tracker.supported());
}

TEST(ReferencedGround, RejectsAPlaneAtBodyHeightAndRecoversWhenStanding)
{
  using pointcloud_to_laserscan::ReferencedGroundTracker;
  ReferencedGroundTracker tracker;
  const auto rotation = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d standing(0., 0., .35), crouched(0., 0., .02);
  const GroundPlane floor{{0., 0., 1.}, .35, true};
  std::vector<Eigen::Vector3d> points;
  for (double x = .6; x < 3.; x += .12) {
    for (double y = -1.; y < 1.; y += .12) {
      points.emplace_back(x, y, -.35);
    }
  }
  for (int i = 0; i < 3; ++i) {
    tracker.observe(floor, 10. + .1 * i, points, rotation, standing);
  }
  ASSERT_TRUE(tracker.supported());
  for (auto & point : points) {point.z() = -.02;}
  EXPECT_FALSE(tracker.observe({}, 10.3, points, rotation, crouched).valid);
  EXPECT_FALSE(tracker.supported());
  for (auto & point : points) {point.z() = -.35;}
  EXPECT_TRUE(tracker.observe(floor, 10.4, points, rotation, standing).valid);
  EXPECT_TRUE(tracker.supported());
}
