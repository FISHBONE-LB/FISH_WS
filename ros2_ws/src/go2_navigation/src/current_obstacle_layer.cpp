#include <algorithm>
#include <limits>
#include "nav2_costmap_2d/obstacle_layer.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace go2_navigation
{
// Independent obstacle_memory owns persistent occupied geometry in LIO mode.
// This layer rebuilds from the short-lived scan buffer each cycle. Otherwise
// ObstacleLayer keeps marks after the upstream memory proves a volume free.
class CurrentObstacleLayer : public nav2_costmap_2d::ObstacleLayer
{
public:
  void updateBounds(double x,double y,double yaw,double * min_x,double * min_y,
    double * max_x,double * max_y) override
  {
    std::lock_guard<nav2_costmap_2d::Costmap2D::mutex_t> guard(*getMutex());
    resetMaps();
    double lo_x=std::numeric_limits<double>::max(),lo_y=lo_x;
    double hi_x=std::numeric_limits<double>::lowest(),hi_y=hi_x;
    const bool scan_current = std::all_of(marking_buffers_.begin(), marking_buffers_.end(),
      [](const auto & buffer) {
        std::lock_guard<nav2_costmap_2d::ObservationBuffer> lock(*buffer);
        return buffer->isCurrent();
      });
    if (scan_current) {
      nav2_costmap_2d::ObstacleLayer::updateBounds(x,y,yaw,&lo_x,&lo_y,&hi_x,&hi_y);
    } else {
      // Nav2's latest-only buffer retains its last cloud even after dropout.
      // Withdraw these scan-only marks and let the terrain and verified memory
      // rebuild the affected bounds. Continue reporting the layer as stale.
      current_ = false;
    }
    // Updating the previous bounds makes the master rebuild vacated cells
    // from current terrain + persistent memory, including inflation halos.
    *min_x=std::min({*min_x,lo_x,previous_min_x_});
    *min_y=std::min({*min_y,lo_y,previous_min_y_});
    *max_x=std::max({*max_x,hi_x,previous_max_x_});
    *max_y=std::max({*max_y,hi_y,previous_max_y_});
    previous_min_x_=lo_x;previous_min_y_=lo_y;
    previous_max_x_=hi_x;previous_max_y_=hi_y;
  }
private:
  double previous_min_x_{std::numeric_limits<double>::max()};
  double previous_min_y_{std::numeric_limits<double>::max()};
  double previous_max_x_{std::numeric_limits<double>::lowest()};
  double previous_max_y_{std::numeric_limits<double>::lowest()};
};
}
PLUGINLIB_EXPORT_CLASS(go2_navigation::CurrentObstacleLayer,nav2_costmap_2d::Layer)
