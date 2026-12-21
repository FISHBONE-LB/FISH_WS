#include "gtest/gtest.h"
#include <chrono>
#include <thread>
#include "behaviortree_cpp_v3/bt_factory.h"
#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/buffer.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"

TEST(RetryArrivalHeading, ChangesOnlyOrientationOnFailureAndResetsForNewClick)
{
  using Pose = geometry_msgs::msg::PoseStamped;
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board = BT::Blackboard::create();
  bool blocked = true;
  factory.registerSimpleAction("TryPlan", [&blocked](BT::TreeNode &) {
    return blocked ? BT::NodeStatus::FAILURE : BT::NodeStatus::SUCCESS;
  });
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<RetryArrivalHeading request='{request}' goal='{goal}' candidate='{candidate}' route='{route}'>"
    "<TryPlan/></RetryArrivalHeading></BehaviorTree></root>", board);
  Pose goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = -2.07;
  goal.pose.position.y = 1.31;
  goal.pose.orientation.w = 1.;
  board->set("goal", goal);
  board->set("request", goal);
  auto try_plan = [&]() {
    EXPECT_EQ(tree.tickRoot(), blocked ? BT::NodeStatus::FAILURE : BT::NodeStatus::SUCCESS);
    const auto candidate = board->get<Pose>("candidate");
    EXPECT_EQ(candidate.header, goal.header);
    EXPECT_EQ(candidate.pose.position, goal.pose.position);
    EXPECT_EQ(board->get<Pose>("goal"), goal);
    tree.haltTree();
    return candidate.pose.orientation.z;
  };
  const double first = try_plan();
  EXPECT_GT(first, 0.);
  // Same click and anchored XY, but the base moved between searches.
  goal.pose.orientation.z = std::sin(.01);
  goal.pose.orientation.w = std::cos(.01);
  board->set("goal", goal);
  blocked = false;
  const double chosen = try_plan();
  EXPECT_LT(chosen, 0.);
  EXPECT_DOUBLE_EQ(try_plan(), chosen);
  auto click = goal;
  click.header.stamp.sec = 42;
  board->set("request", click);
  EXPECT_NEAR(try_plan(), std::sin(.01 + std::acos(-1.)/8.), 1.e-10);
}

TEST(RetryArrivalHeading, OffsetIsBoundedAndNeverAccumulates)
{
  using Pose = geometry_msgs::msg::PoseStamped;
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board = BT::Blackboard::create();
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<RetryArrivalHeading request='{goal}' goal='{goal}' approach_offset='0.05' "
    "candidate='{candidate}' route='{route}'><AlwaysFailure/></RetryArrivalHeading>"
    "</BehaviorTree></root>", board);
  Pose goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = 2.;
  goal.pose.orientation.w = 1.;
  board->set("goal", goal);
  for (int i=0; i<16; ++i) {
    ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
    const auto candidate = board->get<Pose>("candidate");
    EXPECT_DOUBLE_EQ(candidate.pose.position.x, (i % 12 < 4) ? 2. : 1.95);
    EXPECT_DOUBLE_EQ(candidate.pose.position.y, 0.);
    const auto route = board->get<std::vector<Pose>>("route");
    ASSERT_EQ(route.size(), 2u);
    EXPECT_EQ(route.back(), candidate);
    EXPECT_NEAR(std::hypot(route.front().pose.position.x-candidate.pose.position.x,
      route.front().pose.position.y-candidate.pose.position.y), .72, 1.e-6);
    EXPECT_EQ(board->get<Pose>("goal"), goal);
    tree.haltTree();
  }
}

TEST(PathEndsAtGoal, WaitingPoseDoesNotCompleteTheOriginalAction)
{
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board = BT::Blackboard::create();
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<PathEndsAtGoal path='{path}' goal='{goal}'/>"
    "</BehaviorTree></root>", board);
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = 1.;
  board->set("goal", goal);
  auto waiting = goal;
  waiting.pose.position.y = .72;
  nav_msgs::msg::Path path;
  path.header = goal.header;
  path.poses.push_back(waiting);
  board->set("path", path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  tree.haltTree();
  path.poses.back() = goal;
  board->set("path", path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
}

TEST(PathEndsAtGoal, LatticeQuantizationReusesRouteAndCompletesWithoutAcceptingStaging)
{
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board=BT::Blackboard::create();
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id="odom_lio";goal.pose.position.x=1.015;goal.pose.position.y=.015;
  nav_msgs::msg::Path path;path.header=goal.header;path.poses.push_back(goal);
  path.poses.back().pose.position.x=1.;path.poses.back().pose.position.y=0.;
  board->set("goal",goal);board->set("planned_goal",goal);board->set("planned_at",0.);
  board->set("path",path);
  auto tree=factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'><Sequence>"
    "<CanReusePath path='{path}' goal='{goal}' planned_goal='{planned_goal}' "
    "planned_at='{planned_at}' endpoint_tolerance='0.0284'/>"
    "<PathEndsAtGoal path='{path}' goal='{goal}' endpoint_tolerance='0.0284'/>"
    "</Sequence></BehaviorTree></root>",board);
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::SUCCESS);
  tree.haltTree();path.poses.back().pose.position.y=.20;board->set("path",path);
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::FAILURE);
  tree.haltTree();path.poses.back()=goal;board->set("path",path);
  auto changed=goal;changed.pose.position.x+=.5;board->set("goal",changed);
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::FAILURE);
}

TEST(LatestGoalPose, ClickTimeAnchorSurvivesMapCorrectionsAndNewGoalReanchors)
{
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  auto node = std::make_shared<rclcpp::Node>("goal_anchor_test");
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  tf->setUsingDedicatedThread(true);  // The real navigator services TF on a separate thread.
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = "odom_lio";
  transform.child_frame_id = "map";
  transform.transform.rotation.w = 1.0;
  transform.header.stamp.sec = 10;
  transform.transform.translation.x = 1.0;
  ASSERT_TRUE(tf->setTransform(transform, "test"));
  auto board = BT::Blackboard::create();
  board->set("tf_buffer", tf);
  geometry_msgs::msg::PoseStamped input;
  input.header.frame_id = "map";
  input.header.stamp.sec = 10;
  input.pose.position.x = 5.0;
  input.pose.orientation.w = 1.0;
  board->set("goal", input);
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<LatestGoalPose input='{goal}' output='{plan_goal}' anchor_frame='odom_lio'/>"
    "</BehaviorTree></root>", board);
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  EXPECT_DOUBLE_EQ(board->get<geometry_msgs::msg::PoseStamped>("plan_goal").pose.position.x, 6.0);
  transform.header.stamp.sec = 11;
  transform.transform.translation.x = 3.0;
  ASSERT_TRUE(tf->setTransform(transform, "test"));
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  EXPECT_DOUBLE_EQ(board->get<geometry_msgs::msg::PoseStamped>("plan_goal").pose.position.x, 6.0);
  input.header.stamp.sec = 11;
  board->set("goal", input);
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  const auto anchored = board->get<geometry_msgs::msg::PoseStamped>("plan_goal");
  EXPECT_DOUBLE_EQ(anchored.pose.position.x, 8.0);
  EXPECT_EQ(anchored.header.frame_id, "odom_lio");
  EXPECT_EQ(anchored.header.stamp.sec, 0);
}

// Exercise the production XML with Nav2's real retry/pipeline controls. Only
// action servers and time are simulated; no ROS actions or robot commands.
namespace
{
struct ObstacleWaitState
{
  bool occupied{true}, finished{false}, new_goal{false};
  bool path_available{false}, path_valid{true};
  bool follow_blocked{false};
  int plans{0}, waits{0}, follows{0}, halted_waits{0}, spins{0};
};
class SimulatedWait : public BT::StatefulActionNode
{
public:
  SimulatedWait(const std::string & name, const BT::NodeConfiguration & config,
    ObstacleWaitState & state) : StatefulActionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts() {return {BT::InputPort<int>("wait_duration")};}
  BT::NodeStatus onStart() override
  {
    EXPECT_EQ(getInput<int>("wait_duration").value(), 1);
    ++state_.waits; return BT::NodeStatus::RUNNING;
  }
  BT::NodeStatus onRunning() override {return BT::NodeStatus::SUCCESS;}
  void onHalted() override {++state_.halted_waits;}
private:
  ObstacleWaitState & state_;
};
class SimulatedFollow : public BT::StatefulActionNode
{
public:
  SimulatedFollow(const std::string & name, const BT::NodeConfiguration & config,
    ObstacleWaitState & state) : StatefulActionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<std::string>("server_timeout"), BT::InputPort<std::string>("path"),
      BT::InputPort<std::string>("controller_id"), BT::InputPort<std::string>("goal_checker_id")};
  }
  BT::NodeStatus onStart() override {++state_.follows; return onRunning();}
  BT::NodeStatus onRunning() override
  {return state_.follow_blocked ? BT::NodeStatus::FAILURE :
      state_.finished ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;}
  void onHalted() override {}
private:
  ObstacleWaitState & state_;
};
class SimulatedReplan : public BT::StatefulActionNode
{
public:
  SimulatedReplan(const std::string & name,const BT::NodeConfiguration & config,
    ObstacleWaitState & state) : StatefulActionNode(name,config),state_(state) {}
  static BT::PortsList providedPorts()
  {return {BT::InputPort<std::string>("goal"),BT::BidirectionalPort<std::string>("planned_goal")};}
  BT::NodeStatus onStart() override
  {state_.path_available=false;return BT::NodeStatus::RUNNING;}
  BT::NodeStatus onRunning() override
  {return state_.path_available ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;}
  void onHalted() override {}
private:
  ObstacleWaitState & state_;
};
class SimulatedRate : public BT::DecoratorNode
{
public:
  using BT::DecoratorNode::DecoratorNode;
  static BT::PortsList providedPorts() {return {BT::InputPort<double>("hz")};}
  BT::NodeStatus tick() override {return child_node_->executeTick();}
};
void registerObstacleWaitNodes(BT::BehaviorTreeFactory & factory, ObstacleWaitState & state)
{
  factory.registerFromPlugin("/opt/ros/humble/lib/libnav2_recovery_node_bt_node.so");
  factory.registerFromPlugin("/opt/ros/humble/lib/libnav2_pipeline_sequence_bt_node.so");
  factory.registerFromPlugin("/opt/ros/humble/lib/libnav2_round_robin_node_bt_node.so");
  factory.registerSimpleAction("Spin", [&state](BT::TreeNode &) {
      ++state.spins; state.follow_blocked=false; return BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<double>("spin_dist"),BT::InputPort<double>("time_allowance"),
      BT::InputPort<std::string>("server_timeout")});
  factory.registerNodeType<SimulatedRate>("RateController");
  factory.registerBuilder<SimulatedWait>("Wait", [&state](
      const std::string & name, const BT::NodeConfiguration & config) {
      return std::make_unique<SimulatedWait>(name, config, state);
    });
  factory.registerBuilder<SimulatedFollow>("FollowPath", [&state](
      const std::string & name, const BT::NodeConfiguration & config) {
      return std::make_unique<SimulatedFollow>(name, config, state);
    });
  factory.registerSimpleAction("LatestGoalPose", [](BT::TreeNode &) {
      return BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<std::string>("input"), BT::OutputPort<std::string>("output")});
  factory.registerSimpleAction("ComputePathToPose", [&state](BT::TreeNode &) {
      ++state.plans;
      state.path_available = !state.occupied;
      return state.occupied ? BT::NodeStatus::FAILURE : BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<std::string>("server_timeout"), BT::InputPort<std::string>("goal"),
      BT::OutputPort<std::string>("path"), BT::InputPort<std::string>("planner_id")});
  factory.registerSimpleAction("RememberPlanningGoal", [](BT::TreeNode &) {
      return BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<std::string>("goal"), BT::OutputPort<std::string>("planned_goal"),
      BT::OutputPort<double>("planned_at"), BT::InputPort<std::string>("candidate"),
      BT::OutputPort<std::string>("path")});
  factory.registerBuilder<SimulatedReplan>("InvalidatePlanningGoal", [&state](
      const std::string & name, const BT::NodeConfiguration & config) {
      return std::make_unique<SimulatedReplan>(name,config,state);
    });
  factory.registerSimpleCondition("CanReusePath", [&state](BT::TreeNode &) {
      return state.path_available ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }, {BT::InputPort<std::string>("path"), BT::InputPort<std::string>("goal"),
      BT::InputPort<std::string>("planned_goal"), BT::InputPort<double>("planned_at"),
      BT::InputPort<double>("staging_retry")});
  factory.registerSimpleAction("TruncatePathLocal", [](BT::TreeNode &) {
      return BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<std::string>("input_path"),BT::OutputPort<std::string>("output_path"),
      BT::InputPort<double>("distance_forward"),BT::InputPort<double>("distance_backward")});
  factory.registerSimpleCondition("IsPathValid", [&state](BT::TreeNode &) {
      return !state.occupied && state.path_valid ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }, {BT::InputPort<std::string>("path"),BT::InputPort<int>("server_timeout")});
  factory.registerSimpleCondition("GoalUpdated", [&state](BT::TreeNode &) {
      const bool updated = state.new_goal; state.new_goal = false;
      return updated ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    });
}
}  // namespace

TEST(ControllerRecovery, BlockedFollowTurnsButOccupiedGoalOnlyWaits)
{
  for (const auto & filename : {"navigate_w_replanning_and_recovery.xml",
      "navigate_w_replanning_and_recovery_mppi.xml"})
  {
    ObstacleWaitState state; state.occupied=false; state.follow_blocked=true; state.finished=true;
    BT::BehaviorTreeFactory factory; registerObstacleWaitNodes(factory,state);
    auto tree=factory.createTreeFromFile(std::string(OBSTACLE_WAIT_BT_DIR)+"/"+filename);
    auto status=BT::NodeStatus::RUNNING;
    for (int i=0;i<30 && status==BT::NodeStatus::RUNNING;++i) {status=tree.tickRoot();}
    EXPECT_EQ(status,BT::NodeStatus::SUCCESS);
    EXPECT_EQ(state.spins,1); EXPECT_EQ(state.waits,1);
    EXPECT_EQ(state.plans,3);  // Initial plan, then one fresh plan per recovery.
    tree.haltTree();state=ObstacleWaitState{};
    status=BT::NodeStatus::RUNNING;
    for (int i=0;i<100 && status==BT::NodeStatus::RUNNING;++i) {status=tree.tickRoot();}
    EXPECT_EQ(status,BT::NodeStatus::FAILURE);EXPECT_EQ(state.spins,0);
  }
}

TEST(AdaptiveReplanning, ReusesHealthyRouteAndReplansOnlyOnGoalChangeOrBlockage)
{
  for (const auto & filename : {"navigate_w_replanning_and_recovery.xml",
      "navigate_w_replanning_and_recovery_mppi.xml"})
  {
    ObstacleWaitState state; state.occupied=false;
    BT::BehaviorTreeFactory factory; registerObstacleWaitNodes(factory,state);
    auto tree=factory.createTreeFromFile(std::string(OBSTACLE_WAIT_BT_DIR)+"/"+filename);
    for (int i=0;i<20;++i) {EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::RUNNING);}
    EXPECT_EQ(state.plans,1); EXPECT_EQ(state.follows,1);
    // Thousands of validity checks must not replace a healthy path.
    for (int i=0;i<1000;++i) {EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::RUNNING);}
    EXPECT_EQ(state.plans,1);
    state.path_valid=false;
    EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::RUNNING);
    EXPECT_EQ(state.plans,2);
    state.path_valid=true; state.path_available=false;  // Changed requested goal.
    EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::RUNNING);
    EXPECT_EQ(state.plans,3);
    state.finished=true;
    EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::SUCCESS);
    EXPECT_LE(state.plans,5);
    tree.haltTree();
  }
}

TEST(ObstacleWaitRecovery, TemporaryObstacleResumesAndPersistentObstacleTerminates)
{
  for (const auto & filename : {"navigate_w_replanning_and_recovery.xml",
      "navigate_w_replanning_and_recovery_mppi.xml"})
  {
    SCOPED_TRACE(filename);
    ObstacleWaitState state;
    BT::BehaviorTreeFactory factory; registerObstacleWaitNodes(factory, state);
    auto tree = factory.createTreeFromFile(std::string(OBSTACLE_WAIT_BT_DIR) + "/" + filename);
    // A transient obstacle should keep the goal active without motion.
    for (int i = 0; i < 10; ++i) {EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);}
    EXPECT_GT(state.plans, 2); EXPECT_EQ(state.follows, 0);
    state.occupied = false;
    for (int i = 0; i < 3; ++i) {EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);}
    EXPECT_GT(state.follows, 0);
    state.finished = true;
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
    tree.haltTree(); state = ObstacleWaitState{};
    BT::NodeStatus status = BT::NodeStatus::RUNNING;
    for (int i = 0; i < 100 && status == BT::NodeStatus::RUNNING; ++i) {
      status = tree.tickRoot();
    }
    EXPECT_EQ(status, BT::NodeStatus::FAILURE);
    EXPECT_EQ(state.waits, 10); EXPECT_EQ(state.plans, 11); EXPECT_EQ(state.follows, 0);
    tree.haltTree(); state = ObstacleWaitState{};
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);
    state.new_goal = true; state.occupied = false;
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);
    EXPECT_GT(state.halted_waits, 0); EXPECT_GT(state.follows, 0);
    tree.haltTree();  // Cancel while executing remains immediate.
    EXPECT_EQ(tree.rootNode()->status(), BT::NodeStatus::IDLE);
    state = ObstacleWaitState{};
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);
    tree.haltTree();  // Cancel during obstacle waiting halts the wait too.
    EXPECT_EQ(state.halted_waits, 1);
    state = ObstacleWaitState{}; state.occupied = false;
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);
    EXPECT_EQ(state.follows, 1);
    state.occupied = true;  // A person blocks the goal after travel has started.
    for (int i = 0; i < 10; ++i) {EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);}
    EXPECT_GT(state.waits, 2);
    state.occupied = false;
    for (int i = 0; i < 3; ++i) {EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::RUNNING);}
    EXPECT_GT(state.follows, 1);
    state.finished = true;
    EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  }
}

TEST(CanReusePath, ExactRouteDoesNotExpireButStagingAndChangedGoalsDo)
{
  BT::BehaviorTreeFactory factory; factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board = BT::Blackboard::create();
  auto remember = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<RememberPlanningGoal candidate='{candidate}' path='{path}' goal='{goal}' planned_goal='{planned}' planned_at='{at}'/>"
    "</BehaviorTree></root>", board);
  auto reuse = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<CanReusePath path='{path}' goal='{goal}' planned_goal='{planned}' planned_at='{at}'/>"
    "</BehaviorTree></root>", board);
  geometry_msgs::msg::PoseStamped goal; goal.header.frame_id="odom_lio";
  goal.pose.position.x=2.; goal.pose.orientation.w=1.; board->set("goal",goal);
  nav_msgs::msg::Path path; path.header=goal.header; path.poses.push_back(goal);
  board->set("path",path);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  board->set("candidate",path);
  ASSERT_EQ(remember.tickRoot(),BT::NodeStatus::SUCCESS);
  const double recorded=board->get<double>("at");
  board->set("at",recorded-3600.);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::SUCCESS);
  path.poses.back().pose.position.x=1.; board->set("path",path);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  board->set("at",recorded);
  for (int i=0;i<100;++i) {EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::SUCCESS);}
  board->set("at",recorded-2.01);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  board->set("at",recorded);
  goal.pose.orientation.w=0.; goal.pose.orientation.z=1.; board->set("goal",goal);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  goal.pose.position.y=.2; board->set("goal",goal);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  path.poses.clear(); board->set("path",path);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
}

TEST(RememberPlanningGoal, FailedCandidateCannotClearTheExecutingPath)
{
  BT::BehaviorTreeFactory factory;factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board=BT::Blackboard::create();
  auto tree=factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<RememberPlanningGoal candidate='{candidate}' path='{path}' goal='{goal}' "
    "planned_goal='{planned}' planned_at='{at}'/>"
    "</BehaviorTree></root>",board);
  geometry_msgs::msg::PoseStamped goal;goal.header.frame_id="odom_lio";goal.pose.position.x=2.;
  nav_msgs::msg::Path executing;executing.header=goal.header;executing.poses.push_back(goal);
  board->set("goal",goal);board->set("planned",goal);board->set("at",1.);
  board->set("path",executing);board->set("candidate",nav_msgs::msg::Path{});
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::FAILURE);
  EXPECT_EQ(board->get<nav_msgs::msg::Path>("path"),executing);
  EXPECT_DOUBLE_EQ(board->get<double>("at"),1.);
  auto candidate=executing;candidate.poses.back().pose.position.y=.7;
  candidate.header.frame_id="wrong_frame";board->set("candidate",candidate);
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::FAILURE);
  EXPECT_EQ(board->get<nav_msgs::msg::Path>("path"),executing);
  candidate.header.frame_id="odom_lio";board->set("candidate",candidate);
  EXPECT_EQ(tree.tickRoot(),BT::NodeStatus::SUCCESS);
  EXPECT_EQ(board->get<nav_msgs::msg::Path>("path"),candidate);
  EXPECT_EQ(board->get<geometry_msgs::msg::PoseStamped>("planned"),goal);
  EXPECT_GT(board->get<double>("at"),1.);
}

TEST(InvalidatePlanningGoal, PreservesExecutingPathAndRequestsFreshPlan)
{
  BT::BehaviorTreeFactory factory;factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board=BT::Blackboard::create();
  auto invalidate=factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<InvalidatePlanningGoal goal='{goal}' planned_goal='{planned}'/>"
    "</BehaviorTree></root>",board);
  auto reuse=factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<CanReusePath path='{path}' goal='{goal}' planned_goal='{planned}' planned_at='{at}'/>"
    "</BehaviorTree></root>",board);
  geometry_msgs::msg::PoseStamped goal;goal.header.frame_id="odom_lio";goal.pose.position.x=2.;
  nav_msgs::msg::Path path;path.header=goal.header;path.poses.push_back(goal);
  board->set("goal",goal);board->set("planned",goal);board->set("path",path);board->set("at",1.);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::SUCCESS);
  EXPECT_EQ(invalidate.tickRoot(),BT::NodeStatus::RUNNING);
  EXPECT_EQ(board->get<nav_msgs::msg::Path>("path"),path);
  EXPECT_EQ(reuse.tickRoot(),BT::NodeStatus::FAILURE);
  EXPECT_EQ(invalidate.tickRoot(),BT::NodeStatus::RUNNING);
  auto different=goal;different.pose.position.y=1.;board->set("planned",different);
  EXPECT_EQ(invalidate.tickRoot(),BT::NodeStatus::RUNNING);
  board->set("planned",goal);
  EXPECT_EQ(invalidate.tickRoot(),BT::NodeStatus::SUCCESS);
}

TEST(ShortArrivalPath, FreshNearbyRearGoalUsesPivotAndMonotonicTranslation)
{
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  auto node = std::make_shared<rclcpp::Node>("short_arrival_test");
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  auto board = BT::Blackboard::create();
  board->set("node", node);
  board->set("tf_buffer", tf);
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<ShortArrivalPath goal='{goal}' candidate='{short}'/>"
    "</BehaviorTree></root>", board);
  geometry_msgs::msg::TransformStamped frame;
  frame.header.frame_id = "odom_lio";
  frame.child_frame_id = "base_link";
  frame.transform.rotation.w = 1.;
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = -.24;
  goal.pose.position.y = .18;
  goal.pose.orientation.w = 1.;
  board->set("goal", goal);
  frame.header.stamp = node->now() - rclcpp::Duration::from_seconds(1.);
  ASSERT_TRUE(tf->setTransform(frame, "test"));
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  tree.haltTree();
  frame.header.stamp = node->now();
  ASSERT_TRUE(tf->setTransform(frame, "test"));
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  const auto path = board->get<nav_msgs::msg::Path>("short");
  ASSERT_GT(path.poses.size(), 60u);
  double length = 0.;
  for (std::size_t i=1; i<path.poses.size(); ++i) {
    const auto & a = path.poses[i-1].pose.position;
    const auto & b = path.poses[i].pose.position;
    const double delta = std::hypot(b.x-a.x,b.y-a.y);
    EXPECT_LE(delta, .020001);
    length += delta;
  }
  EXPECT_NEAR(length, .30, 1.e-6);
  EXPECT_EQ(path.poses.back().pose.position, goal.pose.position);
  tree.haltTree();
  // Field click just outside the old 80 cm threshold.
  goal.pose.position.x = -.34;
  goal.pose.position.y = -.98;
  board->set("goal", goal);
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  const auto off_axis = board->get<nav_msgs::msg::Path>("short");
  double along = 0.;
  for (const auto & pose : off_axis.poses) {
    const auto & p = pose.pose.position;
    EXPECT_NEAR(.98*p.x - .34*p.y, 0., 1.e-6);
    EXPECT_GE(std::hypot(p.x, p.y), along);
    along = std::hypot(p.x, p.y);
  }
  EXPECT_EQ(off_axis.poses.back().pose.position, goal.pose.position);
  tree.haltTree();
  goal.pose.position.x = 4.1;
  board->set("goal", goal);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  tree.haltTree();
  goal.pose.position.x = 2.;
  goal.pose.position.y = .18;
  board->set("goal", goal);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
}

TEST(ShortArrivalPath, NewBearingAndShortcutUseTheRemainingDetourOnly)
{
  using Pose = geometry_msgs::msg::PoseStamped;
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  auto node = std::make_shared<rclcpp::Node>("detour_test");
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  geometry_msgs::msg::TransformStamped base;
  base.header.frame_id = "odom_lio";
  base.child_frame_id = "base_link";
  base.header.stamp = node->now() - rclcpp::Duration::from_seconds(.05);
  base.transform.rotation.w = 1.;
  ASSERT_TRUE(tf->setTransform(base, "test"));
  auto board = BT::Blackboard::create();
  board->set("tf_buffer", tf);
  board->set("node", node);
  Pose goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = 2.177;
  goal.pose.position.y = -.127;
  goal.pose.orientation.w = 1.;
  board->set("goal", goal);
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'><Sequence>"
    "<LatestGoalPose input='{goal}' output='{route}' anchor_frame='odom_lio' "
    "position_only_approach='true' refresh_bearing='true'/>"
    "<ShortArrivalPath goal='{goal}' remaining='{remaining}' candidate='{short}'/>"
    "</Sequence></BehaviorTree></root>", board);
  nav_msgs::msg::Path path;
  path.header = goal.header;
  Pose first = goal;
  first.pose.position.x = first.pose.position.y = 0.;
  path.poses = {first, goal};
  board->set("remaining", path);
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_LT(board->get<Pose>("route").pose.orientation.z, 0.);
  tree.haltTree();
  base.header.stamp = node->now();
  base.transform.translation.x = 1.61;
  base.transform.translation.y = -1.31;
  ASSERT_TRUE(tf->setTransform(base, "test"));
  // Reject stale untrimmed prefixes, even if they look very long.
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  const auto route = board->get<Pose>("route");
  EXPECT_EQ(route.pose.position, goal.pose.position);
  EXPECT_GT(route.pose.orientation.z, .5);
  tree.haltTree();
  first.pose.position.x = 1.61;
  first.pose.position.y = -1.31;
  Pose side = first;
  side.pose.position.x = .90;
  path.poses = {first, side, goal};
  board->set("remaining", path);
  ASSERT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
  const auto shortcut = board->get<nav_msgs::msg::Path>("short");
  EXPECT_EQ(shortcut.poses.back().pose.position, goal.pose.position);
  EXPECT_EQ(board->get<Pose>("goal"), goal);
  tree.haltTree();
  path.poses = {first, goal};
  board->set("remaining", path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
}

TEST(ConnectLatticeGoal, RejectsNearGoalLoopButAllowsABlockedRouteDetour)
{
  using Pose = geometry_msgs::msg::PoseStamped;
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto board = BT::Blackboard::create();
  auto tree = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<ConnectLatticeGoal goal='{goal}' candidate='{input}' maximum_offset='0.0284' "
    "path='{out}' connection='{tail}'/></BehaviorTree></root>", board);
  Pose goal;
  goal.header.frame_id = "odom_lio";
  board->set("goal", goal);
  nav_msgs::msg::Path path;
  path.header = goal.header;
  for (double x : {.30, .06, .80, .02}) {
    Pose pose = goal;
    pose.pose.position.x = x;
    path.poses.push_back(pose);
  }
  board->set("input",path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  tree.haltTree();
  path.poses.front().pose.position.x = 2.18;
  board->set("input", path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::FAILURE);
  tree.haltTree();
  path.poses[1].pose.position.y = .5;
  board->set("input",path);
  EXPECT_EQ(tree.tickRoot(), BT::NodeStatus::SUCCESS);
}

TEST(GoalAreaAvailable, RejectsCoveredGoalAndWakesOnlyOnClearance)
{
  if (!rclcpp::ok()) {rclcpp::init(0, nullptr);}
  using Grid = nav_msgs::msg::OccupancyGrid;
  auto opts = rclcpp::NodeOptions().arguments(
    {"--ros-args", "-r", "/safety/navigation_global:=/test/confirmed_goal_grid"});
  auto node = std::make_shared<rclcpp::Node>("goal_area_test", opts);
  auto pub = node->create_publisher<Grid>(
    "/test/confirmed_goal_grid", rclcpp::QoS(1).transient_local());
  auto board = BT::Blackboard::create();
  board->set("node", node);
  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(LATEST_GOAL_PLUGIN);
  auto make_tree = [&](std::string wake) {
      return factory.createTreeFromText(
        "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
        "<GoalAreaAvailable goal='{goal}' length='0.38' width='0.175' offset='0.05' "
        "wait_if_blocked='" + wake + "'/></BehaviorTree></root>", board);
    };
  auto check = make_tree("false");
  auto wake = make_tree("true");
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "odom_lio";
  goal.pose.position.x = -.34;
  goal.pose.position.y = -.98;
  goal.pose.orientation.w = 1.;
  board->set("goal", goal);
  Grid grid;
  grid.header.frame_id = "odom_lio";
  grid.info.resolution = .04;
  grid.info.width = grid.info.height = 51;
  grid.info.origin.position.x = -1.36;
  grid.info.origin.position.y = -2.;
  grid.info.origin.orientation.w = 1.;
  grid.data.resize(51*51, 0);
  auto send = [&]() {
      pub->publish(grid);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    };
  for (int i=0; i<100 && !pub->get_subscription_count(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(pub->get_subscription_count(),1u);
  EXPECT_EQ(wake.tickRoot(), BT::NodeStatus::FAILURE);
  grid.data[25*51+30] = 100;  // A post to one side allows another heading.
  send();
  EXPECT_EQ(check.tickRoot(), BT::NodeStatus::SUCCESS);
  // A post inside the body can be clear of the centre and all four edges.
  // Reject this heading without vetoing another heading at the same XY.
  auto heading = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<GoalAreaAvailable goal='{goal}' length='0.30' width='0.175' offset='0.05' "
    "check_heading='true' arrival_path='{route}'/></BehaviorTree></root>", board);
  nav_msgs::msg::Path route;
  route.header = goal.header;
  route.poses.push_back(goal);
  board->set("route", route);
  EXPECT_EQ(heading.tickRoot(), BT::NodeStatus::FAILURE);
  heading.haltTree();
  route.poses.back().pose.orientation.z = std::sqrt(.5);
  route.poses.back().pose.orientation.w = std::sqrt(.5);
  board->set("route", route);
  EXPECT_EQ(heading.tickRoot(), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(wake.tickRoot(), BT::NodeStatus::FAILURE);
  grid.data[25*51+25] = 100;
  send();
  EXPECT_EQ(check.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_EQ(wake.tickRoot(), BT::NodeStatus::RUNNING);
  grid.data[25*51+25] = 0;
  send();
  EXPECT_EQ(wake.tickRoot(), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(wake.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_EQ(check.tickRoot(), BT::NodeStatus::SUCCESS);

  auto reserve = factory.createTreeFromText(
    "<root main_tree_to_execute='Main'><BehaviorTree ID='Main'>"
    "<GoalAreaAvailable goal='{goal}' length='0.30' width='0.175' offset='0.05' "
    "wait_if_blocked='true' reserve_for='{request}'/></BehaviorTree></root>", board);
  auto request = goal;
  request.header.stamp.sec = 1;
  board->set("request", request);
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::FAILURE);  // Unrelated failure.
  grid.data[25*51+25] = 100;
  send();
  ASSERT_EQ(check.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::RUNNING);
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::RUNNING);  // Stale is not clear.
  grid.data[25*51+25] = 0;
  send();
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::SUCCESS);
  grid.data[25*51+25] = 100;
  send();
  ASSERT_EQ(check.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::RUNNING);
  std::this_thread::sleep_for(std::chrono::milliseconds(2850));
  send();
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::FAILURE);
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::FAILURE);
  request.header.stamp.sec++;
  board->set("request", request);
  EXPECT_EQ(reserve.tickRoot(), BT::NodeStatus::RUNNING);
  reserve.haltTree();
}
