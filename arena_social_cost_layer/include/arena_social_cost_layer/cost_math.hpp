#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace arena_social_cost_layer
{

struct PersonalSpaceParams
{
  double base_sigma = 0.45;
  double alert_sigma = 0.75;
  double danger_sigma = 1.2;
  double base_amplitude = 0.5;
  double alert_amplitude = 0.75;
  double danger_amplitude = 1.0;
  double shape = 1.0;  // super-Gaussian exponent, 1.0 = Gaussian
};

/// Normalized (0,1] super-Gaussian cost at offset (dx, dy), shape 1.0 is a Gaussian.
inline double personalSpaceCost(double dx, double dy, double sigma, double amplitude, double shape)
{
  const double d2 = dx * dx + dy * dy;
  return amplitude * std::exp(-std::pow(d2 / (2.0 * sigma * sigma), shape));
}

/// Squared distance from (px,py) to the segment [(ax,ay),(bx,by)].
inline double pointToSegmentDistSq(
  double px, double py, double ax, double ay, double bx, double by)
{
  const double abx = bx - ax;
  const double aby = by - ay;
  const double ab2 = abx * abx + aby * aby;
  double t = 0.0;
  if (ab2 > 1e-9) {
    t = ((px - ax) * abx + (py - ay) * aby) / ab2;
    t = std::clamp(t, 0.0, 1.0);
  }
  const double cx = ax + t * abx;
  const double cy = ay + t * aby;
  const double dx = px - cx;
  const double dy = py - cy;
  return dx * dx + dy * dy;
}

/// Normalized (0,1] cost of (px,py) near the segment between two interaction participants.
inline double groupBetweenCost(
  double px, double py, double ax, double ay, double bx, double by,
  double weight, double sigma, double shape)
{
  const double d2 = pointToSegmentDistSq(px, py, ax, ay, bx, by);
  return weight * std::exp(-std::pow(d2 / (2.0 * sigma * sigma), shape));
}

/// Anisotropic Gaussian around a wheelchair (or a pushed pair), aligned with its heading:
/// sigma_front ahead of it, sigma_back behind it and sigma_side beside it, the front widening with
/// speed. Front and back above side make passing ahead of or behind the chair costlier than passing
/// beside it.
struct AnisotropicParams
{
  double sigma_front = 1.2;  // m ahead of the front at rest
  double sigma_back = 0.9;  // m behind the back
  double sigma_side = 0.45;  // m beside the body
  double front_speed_gain = 0.5;  // s, sigma_front grows by this times the speed
  double amplitude = 1.0;
  double shape = 1.0;  // super-Gaussian exponent, 1.0 = Gaussian
  double cutoff = 2.5;  // sigmas, nothing is painted further out
};

/// Offset of a point from a body that spans `length` m behind its front point (fx, fy) along
/// heading yaw: `along` > 0 ahead of the front, < 0 behind the back, 0 beside the body; `side`
/// across it.
struct BodyOffset
{
  double along;
  double side;
};

inline BodyOffset bodyOffset(
  double px, double py, double fx, double fy, double yaw, double length)
{
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const double u = (px - fx) * c + (py - fy) * s;
  const double v = -(px - fx) * s + (py - fy) * c;
  const double along = u > 0.0 ? u : (u < -length ? u + length : 0.0);
  return {along, v};
}

/// sigma_front at a speed (m/s), never below the one at rest.
inline double frontSigma(const AnisotropicParams & p, double speed)
{
  return p.sigma_front + p.front_speed_gain * std::max(speed, 0.0);
}

/// Distance from the body past which anisotropicCost is 0, for bounding boxes.
inline double anisotropicReach(const AnisotropicParams & p, double speed)
{
  return p.cutoff * std::max({frontSigma(p, speed), p.sigma_back, p.sigma_side});
}

/// Normalized cost at a body offset, 0 beyond `cutoff` sigmas.
inline double anisotropicCost(const BodyOffset & o, const AnisotropicParams & p, double speed)
{
  const double s_along = o.along > 0.0 ? frontSigma(p, speed) : p.sigma_back;
  const double q = (o.along * o.along) / (s_along * s_along) +
    (o.side * o.side) / (p.sigma_side * p.sigma_side);
  if (q > p.cutoff * p.cutoff) {
    return 0.0;
  }
  return p.amplitude * std::exp(-std::pow(q / 2.0, p.shape));
}

/// Time a person needs to move `distance` m sideways at their top speed: at once for someone
/// who can sidestep; by turning at up to `turn_rate` rad/s for someone who must turn to move
/// sideways (a rollator, frame or wheelchair): their sideways offset after t s of turning is
/// (v/w)(1 - cos(w t)), then v per second once they head straight across.
inline double moveTime(double distance, double max_speed, double turn_rate, bool turns)
{
  distance = std::max(distance, 0.0);
  if (max_speed <= 1e-6) {
    return std::numeric_limits<double>::infinity();
  }
  if (!turns) {
    return distance / max_speed;
  }
  if (turn_rate <= 1e-6) {
    return std::numeric_limits<double>::infinity();
  }
  const double arc = max_speed / turn_rate;  // sideways offset once turned a quarter
  if (distance <= arc) {
    return std::acos(1.0 - distance / arc) / turn_rate;
  }
  return M_PI / (2.0 * turn_rate) + (distance - arc) / max_speed;
}

/// Hardship of getting out of the robot's way: the share of the time a person has (from sensing the
/// robot `sense_range` m away, the gap closing at `closing_speed`) that they need to react
/// (`reaction_time`) and move aside (`move_time`); 1 when they cannot make it in time, sense
/// nothing, or will not yield; 0 when the gap is not closing.
inline double hardship(
  double sense_range, double closing_speed, double reaction_time, double move_time, bool yields)
{
  if (!yields || sense_range <= 0.0) {
    return 1.0;
  }
  if (closing_speed <= 1e-3) {
    return 0.0;
  }
  const double have = sense_range / closing_speed;
  return std::clamp((std::max(reaction_time, 0.0) + move_time) / have, 0.0, 1.0);
}

/// A hardship zone around a footprint: the cost is `peak` 2^-(rho^shape), rho the distance from the
/// footprint counted in reaches on each side (ahead, behind, beside), so it is half the peak
/// exactly one reach out; nothing past `cutoff` reaches.
struct ZoneParams
{
  double reach_front = 1.0;  // m past the footprint's front
  double reach_back = 0.3;  // m past its back
  double reach_side = 0.3;  // m past its side
  double half_width = 0.25;  // m, the footprint's half-width
  double peak = 1.0;
  double shape = 4.0;
  double cutoff = 2.0;
};

/// The zone of a person with hardship h moving at `speed` (hardship-weighted zones):
///   reach_front = front_margin + speed reaction_time + h path_ahead
///   reach_back  = back_margin
///   reach_side  = side_margin (1 + h)
///   peak        = min_peak + (1 - min_peak) h
inline ZoneParams hardshipZone(
  double h, double speed, double reaction_time, double half_width, double front_margin,
  double back_margin, double side_margin, double path_ahead, double min_peak, double shape,
  double cutoff)
{
  h = std::clamp(h, 0.0, 1.0);
  ZoneParams z;
  z.reach_front = front_margin + std::max(speed, 0.0) * std::max(reaction_time,
      0.0) + h * path_ahead;
  z.reach_back = back_margin;
  z.reach_side = side_margin * (1.0 + h);
  z.half_width = std::max(half_width, 0.0);
  z.peak = min_peak + (1.0 - min_peak) * h;
  z.shape = shape;
  z.cutoff = cutoff;
  return z;
}

/// Cost of a zone at a body offset (bodyOffset: `along` past the footprint's ends, `side` from its
/// centre line).
inline double zoneCost(const BodyOffset & o, const ZoneParams & z)
{
  const double reach_along = o.along > 0.0 ? z.reach_front : z.reach_back;
  const double side = std::max(std::abs(o.side) - z.half_width, 0.0);
  const double rho2 = (o.along * o.along) / (reach_along * reach_along) +
    (side * side) / (z.reach_side * z.reach_side);
  if (rho2 > z.cutoff * z.cutoff) {
    return 0.0;
  }
  return z.peak * std::exp2(-std::pow(std::sqrt(rho2), z.shape));
}

/// Distance from the footprint past which zoneCost is 0, for bounding boxes.
inline double zoneReach(const ZoneParams & z)
{
  return z.cutoff * std::max({z.reach_front, z.reach_back, z.reach_side}) + z.half_width;
}

/// Whether (x, y) lies inside the polygon (even-odd rule).
inline bool insidePolygon(const std::vector<std::pair<double, double>> & poly, double x, double y)
{
  bool in = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const auto & a = poly[i];
    const auto & b = poly[j];
    if ((a.second > y) != (b.second > y) &&
      x < (b.first - a.first) * (y - a.second) / (b.second - a.second) + a.first)
    {
      in = !in;
    }
  }
  return in;
}

/// Extent of a footprint in the person's frame (x along the heading): how far it reaches ahead of
/// and behind the person's centre, and to either side.
struct Extent
{
  double front = 0.0;
  double back = 0.0;
  double half_width = 0.0;

  /// Grows the extent to hold the body-frame point (u, v).
  void add(double u, double v)
  {
    front = std::max(front, u);
    back = std::max(back, -u);
    half_width = std::max(half_width, std::abs(v));
  }
};

struct Box
{
  double min_x = std::numeric_limits<double>::max();
  double min_y = std::numeric_limits<double>::max();
  double max_x = std::numeric_limits<double>::lowest();
  double max_y = std::numeric_limits<double>::lowest();
};

/// Box around the segment [(ax,ay),(bx,by)] grown by reach on every side.
inline Box segmentBox(double ax, double ay, double bx, double by, double reach)
{
  Box box;
  box.min_x = std::min(ax, bx) - reach;
  box.min_y = std::min(ay, by) - reach;
  box.max_x = std::max(ax, bx) + reach;
  box.max_y = std::max(ay, by) + reach;
  return box;
}

/// Smallest box holding both, a default-constructed Box is the empty box.
inline Box unionBox(const Box & a, const Box & b)
{
  Box box;
  box.min_x = std::min(a.min_x, b.min_x);
  box.min_y = std::min(a.min_y, b.min_y);
  box.max_x = std::max(a.max_x, b.max_x);
  box.max_y = std::max(a.max_y, b.max_y);
  return box;
}

}  // namespace arena_social_cost_layer
