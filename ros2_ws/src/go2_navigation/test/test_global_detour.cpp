#include <algorithm>
#include <cmath>
#include <chrono>
#include <memory>
#include "gtest/gtest.h"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_costmap_2d/inflation_layer.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_core/exceptions.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "pluginlib/class_loader.hpp"

class DetourCostmap : public nav2_costmap_2d::Costmap2DROS
{
public:
  DetourCostmap() : Costmap2DROS("detour_test_costmap")
  {
    global_frame_ = "map";
    layered_costmap_ = std::make_unique<nav2_costmap_2d::LayeredCostmap>("map", false, false);
    layered_costmap_->resizeMap(200, 200, .04, -4., -4.);
    footprint_padding_ = 0.;
    std::vector<geometry_msgs::msg::Point> footprint;
    for (const auto & xy : std::vector<std::pair<double,double>>{
        {.38,.175},{.38,-.175},{-.38,-.175},{-.38,.175}})
    {
      geometry_msgs::msg::Point p; p.x=xy.first; p.y=xy.second; footprint.push_back(p);
    }
    setRobotFootprint(footprint);
  }
};

TEST(GlobalDetour, SimplifiesSafeGridBendsWithoutChangingTheExactGoal)
{
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("simple_route_test");
  auto map=std::make_shared<DetourCostmap>();
  auto tf=std::make_shared<tf2_ros::Buffer>(node->get_clock());
  auto * grid=map->getCostmap();
  // Uniform soft costs force the searched path rather than the direct fast
  // path. There is no reason for any grid staircase or lateral correction.
  for (unsigned int y=0;y<200;++y) {
    for (unsigned int x=0;x<200;++x) {grid->setCost(x,y,30);}
  }
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core","nav2_core::GlobalPlanner");
  auto planner=loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("Simple.preferred_clearance",.60);
  planner->configure(node,"Simple",tf,map);planner->activate();
  geometry_msgs::msg::PoseStamped start,goal;
  start.header.frame_id=goal.header.frame_id="map";
  start.pose.orientation.w=goal.pose.orientation.w=1.;
  start.pose.position.x=-.7;goal.pose.position.x=.7;goal.pose.position.y=.23;
  const auto path=planner->createPlan(start,goal);
  ASSERT_GT(path.poses.size(),2u);
  double length=0.;
  for (std::size_t i=1;i<path.poses.size();++i) {
    const auto & a=path.poses[i-1].pose.position;const auto & b=path.poses[i].pose.position;
    length+=std::hypot(b.x-a.x,b.y-a.y);
  }
  EXPECT_LE(length,std::hypot(1.4,.23)+.015);
  EXPECT_EQ(path.poses.back().pose,goal.pose);
  planner->deactivate();planner->cleanup();
}

TEST(GlobalDetour, RoutesAroundPersonAndReturnsToDirectPathAfterRemoval)
{
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node=std::make_shared<nav2_util::LifecycleNode>("global_detour_test");
  node->declare_parameter("inflation.inflation_radius",.42);
  node->declare_parameter("inflation.cost_scaling_factor",8.);
  auto map=std::make_shared<DetourCostmap>();
  auto tf=std::make_shared<tf2_ros::Buffer>(node->get_clock());
  auto inflation=std::make_shared<nav2_costmap_2d::InflationLayer>();
  map->getLayeredCostmap()->addPlugin(inflation);
  inflation->initialize(map->getLayeredCostmap(),"inflation",tf.get(),node,nullptr);
  map->getLayeredCostmap()->setFootprint(map->getRobotFootprint());
  auto * grid=map->getCostmap();
  auto inflate=[&]() {
      double lx=-4.,ly=-4.,hx=4.,hy=4.;
      inflation->updateBounds(0.,0.,0.,&lx,&ly,&hx,&hy);
      inflation->updateCosts(*grid,0,0,200,200);
    };
  // A standing person blocks a 32 cm wide section of the direct route.
  for (unsigned int y=96;y<104;++y) {
    for (unsigned int x=98;x<102;++x) {grid->setCost(x,y,nav2_costmap_2d::LETHAL_OBSTACLE);}
  }
  inflate();
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core","nav2_core::GlobalPlanner");
  auto planner=loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("GridBased.cost_travel_multiplier", 3.0);
  planner->configure(node,"GridBased",tf,map); planner->activate();
  geometry_msgs::msg::PoseStamped start,goal;
  start.header.frame_id=goal.header.frame_id="map";
  start.pose.orientation.w=goal.pose.orientation.w=1.;
  start.pose.position.x=-1.; goal.pose.position.x=1.;
  auto path=planner->createPlan(start,goal);
  ASSERT_FALSE(path.poses.empty());
  double lateral=0.;
  for (const auto & p:path.poses) {
    lateral=std::max(lateral,std::abs(p.pose.position.y));
    unsigned int x,y; ASSERT_TRUE(grid->worldToMap(p.pose.position.x,p.pose.position.y,x,y));
    EXPECT_LT(grid->getCost(x,y),nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  }
  EXPECT_GT(lateral,.40);  // Leave clearance beyond the hard body width.
  EXPECT_GT(std::abs(path.poses.at(8).pose.position.y),.09);
  const auto wider = loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("Wide.cost_travel_multiplier", 3.0);
  node->declare_parameter("Wide.preferred_clearance", .60);
  wider->configure(node, "Wide", tf, map);
  wider->activate();
  const auto wide_path = wider->createPlan(start, goal);
  ASSERT_FALSE(wide_path.poses.empty());
  double wide_lateral = 0.;
  for (const auto & p : wide_path.poses) {
    wide_lateral = std::max(wide_lateral, std::abs(p.pose.position.y));
  }
  EXPECT_GT(wide_lateral, lateral + .06);
  // Repeated replans must retain the actual smoothed route delivered to
  // the controller, instead of comparing/caching an unwidened centreline.
  for (int iteration = 0; iteration < 3; ++iteration) {
    const auto repeated = wider->createPlan(start, goal);
    ASSERT_GE(repeated.poses.size(), wide_path.poses.size());
    ASSERT_LE(repeated.poses.size(), wide_path.poses.size() + 1);
    const auto offset = repeated.poses.size() - wide_path.poses.size();
    for (size_t i = 0; i < repeated.poses.size(); ++i) {
      if (i >= offset) {EXPECT_EQ(repeated.poses[i].pose, wide_path.poses[i-offset].pose);}
    }
  }

  const auto side = [](const nav_msgs::msg::Path & route) {
      const auto closest = std::min_element(route.poses.begin(), route.poses.end(),
          [](const auto & a, const auto & b) {
            return std::abs(a.pose.position.x) < std::abs(b.pose.position.x);
          });
      return closest->pose.position.y > 0. ? 1 : -1;
    };
  const int original_side = side(path);
  auto reference = loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("Reference.cost_travel_multiplier", 3.0);
  node->declare_parameter("Reference.path_switch_cost_margin", 0.);
  reference->configure(node, "Reference", tf, map);
  reference->activate();
  // A slight cost change favours the other side without invalidating this route.
  for (unsigned int x=80;x<120;++x) {
    for (unsigned int y=80;y<120;++y) {
      if ((y >= 100 ? 1 : -1) != original_side) {continue;}
      const auto cost = grid->getCost(x,y);
      if (cost < 245) {grid->setCost(x,y,cost+7);}
    }
  }
  auto alternative = reference->createPlan(start, goal);
  ASSERT_FALSE(alternative.poses.empty());
  EXPECT_NE(side(alternative),original_side);
  path=planner->createPlan(start,goal);
  ASSERT_FALSE(path.poses.empty());
  EXPECT_EQ(side(path),original_side);

  // A new obstacle cuts across the committed side. Switch on the first replan.
  for (unsigned int y=0;y<200;++y) {
    if ((y >= 100 ? 1 : -1) == original_side) {
      grid->setCost(100,y,nav2_costmap_2d::LETHAL_OBSTACLE);
    }
  }
  path=planner->createPlan(start,goal);
  ASSERT_FALSE(path.poses.empty());
  EXPECT_NE(side(path),original_side);
  const auto changed_wide = wider->createPlan(start,goal);
  ASSERT_FALSE(changed_wide.poses.empty());
  EXPECT_NE(side(changed_wide),original_side);
  for (const auto & p : changed_wide.poses) {
    unsigned int x,y;
    ASSERT_TRUE(grid->worldToMap(p.pose.position.x,p.pose.position.y,x,y));
    EXPECT_LT(grid->getCost(x,y),nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  }
  reference->deactivate(); reference->cleanup();
  grid->resetMap(0,0,200,200); inflation->reset(); inflate();
  path=planner->createPlan(start,goal); ASSERT_FALSE(path.poses.empty());
  for (const auto & p:path.poses) {EXPECT_LT(std::abs(p.pose.position.y),.08);}
  auto angled_start = start;
  auto angled_goal = goal;
  angled_start.pose.position.y = -.113;
  angled_goal.pose.position.y = .637;
  for (unsigned int x = 80; x < 120; ++x) {
    grid->setCost(x, 104, 15);
  }
  const auto straight = wider->createPlan(angled_start, angled_goal);
  ASSERT_GT(straight.poses.size(), 30u);
  EXPECT_EQ(straight.poses.front().pose.position, angled_start.pose.position);
  EXPECT_EQ(straight.poses.back().pose, angled_goal.pose);
  for (const auto & p : straight.poses) {
    const double dx = p.pose.position.x - angled_start.pose.position.x;
    EXPECT_NEAR(p.pose.position.y, -.113 + .375 * dx, 1.e-7);
  }
  // At the production 4 cm resolution, the cells leave 48 cm of clearance.
  // Wider soft inflation must still keep that corridor open.
  grid->resetMap(0,0,200,200);
  for (unsigned int x=0;x<200;++x) {
    grid->setCost(x,93,nav2_costmap_2d::LETHAL_OBSTACLE);
    grid->setCost(x,106,nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  inflation->reset(); inflate();
  path=planner->createPlan(start,goal); ASSERT_FALSE(path.poses.empty());
  for (const auto & p:path.poses) {EXPECT_LT(std::abs(p.pose.position.y),.10);}
  const auto narrow_path = wider->createPlan(start, goal);
  ASSERT_FALSE(narrow_path.poses.empty());
  for (const auto & p : narrow_path.poses) {EXPECT_LT(std::abs(p.pose.position.y), .10);}

  grid->resetMap(0,0,200,200);
  unsigned int gx, gy;
  ASSERT_TRUE(grid->worldToMap(goal.pose.position.x, goal.pose.position.y, gx, gy));
  grid->setCost(gx, gy, nav2_costmap_2d::LETHAL_OBSTACLE);
  inflation->reset(); inflate();
  auto staging = loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("Staging.stage_at_occupied_goal", true);
  staging->configure(node, "Staging", tf, map);
  staging->activate();
  EXPECT_TRUE(planner->createPlan(start, goal).poses.empty());
  auto waiting = staging->createPlan(start, goal);
  ASSERT_FALSE(waiting.poses.empty());
  const auto & end = waiting.poses.back().pose.position;
  EXPECT_GT(std::abs(end.y), .60);
  EXPECT_NEAR(std::hypot(end.x - goal.pose.position.x, end.y - goal.pose.position.y), .72, .001);
  EXPECT_TRUE(staging->createPlan(waiting.poses.back(), goal).poses.empty());
  grid->resetMap(0,0,200,200); inflation->reset(); inflate();
  path = planner->createPlan(waiting.poses.back(), goal);
  ASSERT_FALSE(path.poses.empty());
  EXPECT_EQ(path.poses.back().pose, goal.pose);
  EXPECT_TRUE(staging->createPlan(start, goal).poses.empty());
  staging->deactivate(); staging->cleanup();
  wider->deactivate(); wider->cleanup();
  planner->deactivate(); planner->cleanup();
}

TEST(GlobalDetour, DirectKnownFreeRoutePrecedesSearchAndRechecksEveryRequest)
{
  if (!rclcpp::ok()) {rclcpp::init(0,nullptr);}
  auto node = std::make_shared<nav2_util::LifecycleNode>("direct_route_test");
  auto map = std::make_shared<DetourCostmap>();
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core","nav2_core::GlobalPlanner");
  auto planner = loader.createSharedInstance("go2_navigation::ExactGoalSmac2D");
  node->declare_parameter("Fast.preferred_clearance", .60);
  // A* cannot finish this long route within a single search expansion.
  // Success in known free space therefore verifies the pre-search fast path.
  node->declare_parameter("Fast.max_iterations", 1);
  node->declare_parameter("Fast.allow_unknown", true);
  planner->configure(node, "Fast", tf, map); planner->activate();
  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = goal.header.frame_id = "map";
  start.pose.orientation.w = goal.pose.orientation.w = 1.;
  start.pose.position.x = start.pose.position.y = -2.98;
  goal.pose.position.x = goal.pose.position.y = 2.98;
  auto * grid = map->getCostmap();
  const auto check_direct = [&]() {
      const auto path = planner->createPlan(start,goal);
      ASSERT_GT(path.poses.size(), 100u);
      EXPECT_EQ(path.poses.front().pose.position, start.pose.position);
      EXPECT_EQ(path.poses.back().pose, goal.pose);
      for (const auto & p : path.poses) {
        EXPECT_NEAR(p.pose.position.x, p.pose.position.y, 1.e-9);
      }
    };
  const auto requires_search = [&]() {
      try {
        const auto path = planner->createPlan(start,goal);
        EXPECT_TRUE(path.poses.empty());
      } catch (const nav2_core::PlannerException &) {
        // Smac rejects this one-expansion search. No stale direct path escapes.
      }
    };
  check_direct();
  // The common LIO policy allows a straight route through a shallow, known
  // soft band instead of steering around tiny cost differences. A higher
  // band/unknown/new obstacle must still force a checked search.
  node->set_parameter(rclcpp::Parameter("Fast.direct_path_max_cost",35));
  grid->setCost(100,100,30);check_direct();
  grid->setCost(100,100,36);requires_search();
  grid->setCost(100,100,0);
  node->set_parameter(rclcpp::Parameter("Fast.direct_path_max_cost",20));
  // A new obstacle, unknown cell or soft inflated band invalidates the shortcut.
  for (const unsigned char cost : {nav2_costmap_2d::LETHAL_OBSTACLE,
      nav2_costmap_2d::NO_INFORMATION, static_cast<unsigned char>(21)})
  {
    grid->setCost(100,100,cost); requires_search();
    grid->setCost(100,100,nav2_costmap_2d::FREE_SPACE); check_direct();
  }
  // Corner-adjacent cells matter even though the centreline misses them.
  grid->setCost(99,100,nav2_costmap_2d::LETHAL_OBSTACLE); requires_search();
  grid->resetMap(0,0,200,200);
  // An occupied start or goal must not be accepted by the direct shortcut.
  for (unsigned int cell : {25u,174u}) {
    grid->setCost(cell,cell,nav2_costmap_2d::LETHAL_OBSTACLE); requires_search();
    grid->resetMap(0,0,200,200);
  }
  check_direct();
  const auto before = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) {planner->createPlan(start,goal);}
  std::cout << "Known-free direct route mean ms: " <<
    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count()/100.
            << std::endl;
  planner->deactivate(); planner->cleanup();
}
