#include <cmath>
#include <vector>
#include "gtest/gtest.h"
#include "go2_lio_navigation/terrain_geometry.hpp"

TEST(TerrainGrid, StaticWorldPointKeepsSameCellAcrossRobotJitter)
{
  for (double resolution : {0.04, 0.08, 0.10}) {
    for (double point : {-3.193, -0.031, 0.019, 2.413}) {
      const double expected = (std::floor(point / resolution) + 0.5) * resolution;
      for (int i = -25; i <= 25; ++i) {
        double origin = go2_lio_navigation::aligned_grid_origin(i * .001, 250, resolution);
        double index = std::floor((point - origin) / resolution);
        EXPECT_NEAR(origin + (index + .5) * resolution, expected, 1.e-10);
      }
    }
  }
}

TEST(TerrainGrid, NavigationRefinementSharesWorldBoundaries)
{
  for (double center : {-2.831, -.001, 0., .037, 5.279}) {
    double origin = go2_lio_navigation::aligned_grid_origin(center, 125, .08);
    EXPECT_NEAR(origin / .04, std::round(origin / .04), 1.e-10);
    EXPECT_NEAR(origin / .08, std::round(origin / .08), 1.e-10);
    EXPECT_LE(origin, center - 5. + 1.e-9);
    EXPECT_GT(origin + 10., center + 4.92 - 1.e-9);
  }
}

namespace {
struct SurfaceCell {std::size_t count{2};double minimum{0.};};
}

TEST(TerrainSlope, IsolatedFiveCentimetreNoiseDoesNotMakeFlatFloorLethal)
{
  std::vector<SurfaceCell> cells(81);
  cells[4*9+4].minimum=.05;
  for(int y=1;y<8;++y)for(int x=1;x<8;++x) {
    EXPECT_LT(go2_lio_navigation::surface_slope(cells,9,9,x,y,.08,.24,2),10.);
  }
}

TEST(TerrainSlope, MeasuresTrueInclinesAndRejectsCollinearSupport)
{
  for(double degrees:{15.,35.,45.}) {
    std::vector<SurfaceCell> cells(81);
    for(int y=0;y<9;++y)for(int x=0;x<9;++x) {
      cells[y*9+x].minimum=.08*x*std::tan(degrees*3.14159265358979323846/180.);
    }
    EXPECT_NEAR(go2_lio_navigation::surface_slope(cells,9,9,4,4,.08,.24,2),degrees,1.e-8);
    for(int y=0;y<9;++y)for(int x=0;x<9;++x)if(y!=4)cells[y*9+x].count=0;
    EXPECT_EQ(go2_lio_navigation::surface_slope(cells,9,9,4,4,.08,.24,2),0.);
  }
}

namespace
{
using go2_lio_navigation::Surface;

struct TerrainPatch
{
  std::vector<SurfaceCell> cells = std::vector<SurfaceCell>(81);
  std::vector<Surface> surfaces = std::vector<Surface>(81, Surface::Floor);

  void set(int x, int y, double low, double high)
  {
    cells[9*y+x].minimum = low;
    surfaces[9*y+x] = go2_lio_navigation::surface_kind(low, high, 0.);
  }

  go2_lio_navigation::TerrainGradient at(int x, int y) const
  {
    return go2_lio_navigation::terrain_gradient(cells, 9, 9, x, y, .08, .24, 2, surfaces, .15);
  }
};
}

TEST(TerrainEdge, WallAndBoxDoNotExtendOntoObservedLevelFloor)
{
  for (int rows : {3, 9}) {
    TerrainPatch patch;
    for (int y = 0; y < rows; ++y) {
      for (int x = 5; x < 9; ++x) {patch.set(x, y, .32, .43);}
    }
    const int y = rows/2;
    EXPECT_DOUBLE_EQ(patch.at(4,y).step, 0.);
    EXPECT_DOUBLE_EQ(patch.at(4,y).slope, 0.);
    EXPECT_DOUBLE_EQ(patch.at(3,y).slope, 0.);
    EXPECT_DOUBLE_EQ(patch.at(5,y).step, .32);
    patch.surfaces.clear();
    EXPECT_DOUBLE_EQ(patch.at(4,y).step, .32);
    if (rows == 9) {EXPECT_GT(patch.at(3,y).slope, 30.);}
  }
}

TEST(TerrainEdge, PreserveDropStepAndMixedHeightColumn)
{
  TerrainPatch patch;
  patch.set(5, 4, .18, .18);
  EXPECT_DOUBLE_EQ(patch.at(5,4).step, .18);
  patch.set(3, 4, -.23, -.23);
  EXPECT_DOUBLE_EQ(patch.at(4,4).step, .23);
  patch.set(3, 4, 0., 0.);
  patch.set(4, 4, 0., .24);
  EXPECT_EQ(patch.surfaces[40], Surface::Other);
  EXPECT_DOUBLE_EQ(patch.at(4,4).step, .18);
}

TEST(TerrainEdge, SparseOrCollinearFloorDoesNotWaiveStep)
{
  TerrainPatch patch;
  for (int i=0; i<81; ++i) {
    if (i/9 != 4) {patch.cells[i].count=1;}
  }
  patch.set(5, 4, .31, .31);
  EXPECT_DOUBLE_EQ(patch.at(4,4).step, .31);
}

TEST(TerrainEdge, SecondFloorDirectionMayBridgeOneMissingScanLine)
{
  TerrainPatch patch;
  for (int i=0; i<81; ++i) {
    if (i/9 != 4 && i/9 != 6) {patch.cells[i].count=0;}
  }
  patch.set(4, 4, -.03, .01);
  patch.set(5, 4, .13, .14);
  EXPECT_NEAR(patch.at(4,4).step, .03, 1.e-9);
  EXPECT_NEAR(patch.at(5,4).step, .16, 1.e-9);
  patch.set(4, 4, 0., .01);
  EXPECT_NEAR(patch.at(4,4).step, .13, 1.e-9);
}

TEST(TerrainEdge, SteepRampIsNotFlatGround)
{
  TerrainPatch patch;
  for (int y=0; y<9; ++y) {
    for (int x=0; x<9; ++x) {
      const double z = (x-4)*.08;
      patch.set(x,y,z,z);
    }
  }
  EXPECT_NEAR(patch.at(4,4).slope, 45., 1.e-8);
}
