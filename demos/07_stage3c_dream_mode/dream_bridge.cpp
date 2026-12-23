// Clean FP64 C++ bridge for Stage-3C Real 3D MuJoCo Zero-Shot Dream Mode Audit
#define DC_USE_DOUBLE
#include "../../core/dream_cortex.hpp"
#include <cmath>
#include <cstring>

using namespace dreamcortex;

struct DreamHandle {
  DreamCortexDNA dna;
  DreamOrganism  org;
};

extern "C" {

void *dream_create(const float *dna_floats) {
  auto *h = new DreamHandle();
  h->dna.decode(dna_floats);
  h->org.reset_blank();
  return h;
}

void dream_destroy(void *ptr) {
  delete static_cast<DreamHandle *>(ptr);
}

void dream_reset_blank(void *ptr) {
  static_cast<DreamHandle *>(ptr)->org.reset_blank();
}

void dream_learn_transition(void *ptr, int action_idx,
                            double dx_b, double dy_b, double dyaw, double r22,
                            int plasticity_enabled) {
  auto *h = static_cast<DreamHandle *>(ptr);
  h->org.learn_transition(h->dna, action_idx, dx_b, dy_b, dyaw, r22, plasticity_enabled != 0);
}

void dream_get_world_model(void *ptr, double *out_w24) {
  auto *h = static_cast<DreamHandle *>(ptr);
  for (int o = 0; o < DC_OBS_DIM; o++)
    for (int a = 0; a < DC_N_ACT; a++)
      out_w24[o * DC_N_ACT + a] = h->org.W_world[o][a];
}

int dream_choose_action(void *ptr,
                        double x0, double y0, double yaw0, double r22_cur,
                        double gx_w, double gy_w,
                        const double *haz_xyr, int n_haz, double y_wall,
                        int horizon,
                        double *out_best_score,
                        double *out_traj_xy) {
  auto *h = static_cast<DreamHandle *>(ptr);
  Hazard haz[4];
  int nh = n_haz > 4 ? 4 : n_haz;
  for (int i = 0; i < nh; i++) {
    haz[i].x = haz_xyr[3 * i + 0];
    haz[i].y = haz_xyr[3 * i + 1];
    haz[i].r = haz_xyr[3 * i + 2];
  }
  return h->org.choose_action(h->dna, x0, y0, yaw0, r22_cur,
                              gx_w, gy_w, haz, nh, y_wall, horizon,
                              out_best_score, out_traj_xy);
}

// Export ALL 36 candidate 2-phase imagined trajectories + their D_psi dream scores for Figure 7!
void dream_inspect_all_plans(void *ptr,
                             double x0, double y0, double yaw0,
                             double gx_w, double gy_w,
                             const double *haz_xyr, int n_haz, double y_wall,
                             int horizon,
                             double *out_scores36,
                             double *out_trajs_xy) {
  auto *h = static_cast<DreamHandle *>(ptr);
  Hazard haz[4];
  int nh = n_haz > 4 ? 4 : n_haz;
  for (int i = 0; i < nh; i++) {
    haz[i].x = haz_xyr[3 * i + 0];
    haz[i].y = haz_xyr[3 * i + 1];
    haz[i].r = haz_xyr[3 * i + 2];
  }
  int h1 = (horizon + 1) / 2;
  int stride = 2 * (horizon + 1);
  int idx = 0;
  for (int a0 = 0; a0 < DC_N_ACT; a0++) {
    for (int a1 = 0; a1 < DC_N_ACT; a1++) {
      double px = x0, py = y0, pyaw = yaw0;
      double m_st[2] = {0.0, 0.0};
      double disc = 1.0, acc_v = 0.0;
      out_trajs_xy[idx * stride + 0] = px;
      out_trajs_xy[idx * stride + 1] = py;
      for (int k = 0; k < horizon; k++) {
        int a = (k < h1) ? a0 : a1;
        double r22_p = 1.0;
        h->org.imagine_step(a, px, py, pyaw, r22_p);
        out_trajs_xy[idx * stride + 2*(k+1) + 0] = px;
        out_trajs_xy[idx * stride + 2*(k+1) + 1] = py;

        double c = std::cos(pyaw), s = std::sin(pyaw);
        double dxg = gx_w - px, dyg = gy_w - py;
        double gx_e =  c * dxg + s * dyg;
        double gy_e = -s * dxg + c * dyg;
        double dg   = std::sqrt(gx_e * gx_e + gy_e * gy_e);

        double dh_min = 1.0, hx_e = 1.2, hy_e = 0.0;
        sense_local_cliff(px, py, pyaw, haz, nh, y_wall, dh_min, hx_e, hy_e);

        double x_in[DC_IN] = {
          gx_e / 1.2, std::fabs(gy_e) / 1.2, dg / 1.2,
          hx_e / 1.2, std::fabs(hy_e) / 1.2, dc_clamp(dh_min / 0.5, -1.0, 2.0),
          h->dna.r22_gain * (r22_p - 0.5), m_st[0], m_st[1], 1.0
        };
        double v_k = 0.0;
        h->dna.eval_critic(x_in, v_k, m_st);
        double step_w = (k == horizon - 1) ? h->dna.term_v_boost : 1.0;
        acc_v += disc * step_w * v_k;
        disc *= h->dna.gamma;
      }
      out_scores36[idx] = acc_v + h->dna.beta_term * m_st[0];
      idx++;
    }
  }
}

double dream_max_u_think(void *ptr) {
  return static_cast<DreamHandle *>(ptr)->org.max_u_think;
}

int dream_total_steps(void *ptr) {
  return static_cast<DreamHandle *>(ptr)->org.dream_steps_total;
}

} // extern "C"
