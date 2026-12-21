#pragma once

#include <cmath>
#include <algorithm>
#include <vector>

namespace go2_lio_navigation
{
// A rolling window may move by whole cells, but world cell boundaries must
// not slide with gait/odometry jitter. Local 8 cm cells then also align with
// the 4 cm and 8 cm navigation overlays.
inline double aligned_grid_origin(double center, int cells, double resolution)
{
  return std::floor((center - 0.5 * cells * resolution) / resolution + 1.e-9) * resolution;
}

enum class Surface {Other, Floor, Raised};

// Classify only observed columns. Mixed-height columns (including a pole
// and floor in one cell) must never qualify for a floor correction.
inline Surface surface_kind(double low, double high, double ground_z)
{
  if (low >= ground_z - .04 && high <= ground_z + .04) {return Surface::Floor;}
  if (low >= ground_z + .10) {return Surface::Raised;}
  return Surface::Other;
}

// Estimate a surface over a physical neighbourhood, rather than turning one
// noisy 8 cm height difference into a 30 degree slope. Steps and vertical
// extents are checked separately and must never be smoothed away here.
template<class Cell>
double surface_slope(const std::vector<Cell> & cells, int width, int height,
  int x, int y, double resolution, double baseline, int minimum_points,
  const std::vector<Surface> * surfaces = nullptr, double fallback = 0.)
{
  const int radius = std::max(1, static_cast<int>(std::ceil(baseline / resolution)));
  double n=0., sx=0., sy=0., sz=0., sxx=0., syy=0., sxy=0., sxz=0., syz=0.;
  for (int ny=std::max(0,y-radius); ny<=std::min(height-1,y+radius); ++ny) {
    for (int nx=std::max(0,x-radius); nx<=std::min(width-1,x+radius); ++nx) {
      if (surfaces && (*surfaces)[ny*width+nx] == Surface::Raised) {continue;}
      const auto & cell=cells[ny*width+nx];
      if (cell.count<static_cast<std::size_t>(minimum_points)) {continue;}
      const double dx=(nx-x)*resolution, dy=(ny-y)*resolution, z=cell.minimum;
      n+=1.;sx+=dx;sy+=dy;sz+=z;sxx+=dx*dx;syy+=dy*dy;sxy+=dx*dy;
      sxz+=dx*z;syz+=dy*z;
    }
  }
  if (n<6.) {return fallback;}
  const double xx=sxx-sx*sx/n, yy=syy-sy*sy/n, xy=sxy-sx*sy/n;
  const double xz=sxz-sx*sz/n, yz=syz-sy*sz/n, determinant=xx*yy-xy*xy;
  if (std::min(xx,yy)/n<baseline*baseline/16. || determinant<=1.e-12) {return fallback;}
  return std::atan(std::hypot((xz*yy-yz*xy)/determinant,
    (yz*xx-xz*xy)/determinant))*180./3.14159265358979323846;
}

struct TerrainGradient
{
  double step;
  double slope;
};

template<class Cell>
TerrainGradient terrain_gradient(const std::vector<Cell> & cells, int width, int height,
  int x, int y, double resolution, double baseline, int minimum_points,
  const std::vector<Surface> & surfaces, double max_step_height)
{
  const int index = y * width + x;
  const double z = cells[index].minimum;
  const bool floor = !surfaces.empty() && surfaces[index] == Surface::Floor;
  double step = 0., floor_step = 0.;
  int first_x = 0, first_y = 0;
  bool supported = false;
  for (int ny = std::max(0, y-1); ny <= std::min(height-1, y+1); ++ny) {
    for (int nx = std::max(0, x-1); nx <= std::min(width-1, x+1); ++nx) {
      const int i = ny * width + nx;
      if (i == index || cells[i].count < static_cast<std::size_t>(minimum_points)) {continue;}
      const double dz = cells[i].minimum - z;
      step = std::max(step, std::abs(dz));
      if (!floor) {continue;}
      // The high side still sees the complete step. Never omit a drop.
      if (dz < max_step_height || surfaces[i] != Surface::Raised) {
        floor_step = std::max(floor_step, std::abs(dz));
      }
      if (surfaces[i] == Surface::Floor) {
        if (!first_x && !first_y) {
          first_x = nx-x;
          first_y = ny-y;
        } else if (first_x * (ny-y) != first_y * (nx-x)) {
          supported = true;  // Two independent directions on the measured floor.
        }
      }
    }
  }
  // L1 scan lines can leave alternate cells empty. With an immediate
  // floor neighbour, allow the second direction up to two cells away.
  if (!supported && (first_x || first_y) && resolution <= .08) {
    for (int ny = std::max(0, y-2); ny <= std::min(height-1, y+2); ++ny) {
      for (int nx = std::max(0, x-2); nx <= std::min(width-1, x+2); ++nx) {
        const int i = ny * width + nx;
        if (surfaces[i] == Surface::Floor &&
          cells[i].count >= static_cast<std::size_t>(minimum_points) &&
          first_x * (ny-y) != first_y * (nx-x)) {supported = true;}
      }
    }
  }
  const double slope = surface_slope(
    cells, width, height, x, y, resolution, baseline, minimum_points);
  if (!supported) {return {step, slope};}
  // If removing the raised columns leaves a degenerate fit, retain the
  // original slope. Never steepen an otherwise traversable surface.
  const double flat = surface_slope(
    cells, width, height, x, y, resolution, baseline, minimum_points, &surfaces, slope);
  return {floor_step, std::min(flat, slope)};
}
}  // namespace go2_lio_navigation
