//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file transfer.cpp
//! \brief Fourier shell transfers of kinetic and magnetic energy in periodic MHD.
//
// A row T_XY(Q,K) measures the volume-averaged rate of energy gain of reservoir Y in
// shell K from reservoir X in shell Q. U denotes kinetic energy (w = sqrt(rho) u) and
// B denotes magnetic energy (cell-centred B in units with mu_0 = 1). The mediating
// field contains all modes, including its mean. The measurement is instantaneous.

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/coordinates.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "fft/pencil_fft.hpp"
#include "outputs.hpp"

namespace transfer {
using Field = DvceArray4D<double>;
using Modes = fft::CplxArray1D;
using Cells = Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>;
enum Channel {UUa, UUc, BBa, BBc, UBT, BUT, UBP, BUP, nchannel};

void Fail(const std::string &block, const std::string &message) {
  std::cout << "### FATAL ERROR in transfer output block '" << block << "': "
            << message << std::endl;
  std::exit(EXIT_FAILURE);
}

// The periodic centered difference follows the derivative used in Philipp Grete's
// energy-transfer-analysis (MPIderivHelperFuncs, MPIderiv2). Applying its exact Fourier
// symbol gives the same two-point stencil across MeshBlock and rank boundaries without
// a second ghost exchange. Fourier differentiation uses i 2 pi k/L on the same
// grid. Both symbols are odd, with zero derivative at an even grid's Nyquist mode
// to keep the inverse real. Products retain the original grid resolution.
struct Derivative {
  fft::SpectralSlab slab;
  DvceArray1D<double> symbol[3];

  void Init(const int n[3], const double length[3], bool fourier) {
    for (int d = 0; d < 3; ++d) {
      symbol[d] = DvceArray1D<double>("transfer_D", n[d]);
      auto h = Kokkos::create_mirror_view(symbol[d]);
      for (int m = 0; m < n[d]; ++m) {
        const int k = m <= (n[d]-1)/2 ? m : m-n[d];
        if (m == 0 || (n[d]%2 == 0 && m == n[d]/2)) {
          h(m) = 0.0;
        } else {
          h(m) = fourier ? 2.0*M_PI*k/length[d] :
                 std::sin(2.0*M_PI*k/n[d]) * n[d]/length[d];
        }
      }
      Kokkos::deep_copy(symbol[d], h);
    }
  }

  KOKKOS_INLINE_FUNCTION
  fft::Complex Apply(std::int64_t f, int d, fft::Complex a) const {
    if (d < 0) return a;
    int x, y, z;
    slab.Global(f, x, y, z);
    const double k = symbol[d](d == 0 ? x : (d == 1 ? y : z));
    return fft::Complex(-k*a.imag(), k*a.real());
  }
};

// MeshBlock-interior coordinates for all real-space operations.
struct Fluid {
  DvceArray5D<Real> prim, bcc;
  int is, js, ks;

  KOKKOS_INLINE_FUNCTION
  double Rho(int m, int k, int j, int i) const {
    return prim(m, IDN, k+ks, j+js, i+is);
  }

  KOKKOS_INLINE_FUNCTION
  double U(int d, int m, int k, int j, int i) const {
    return prim(m, IVX+d, k+ks, j+js, i+is);
  }

  KOKKOS_INLINE_FUNCTION
  double B(int d, int m, int k, int j, int i) const {
    return bcc(m, IBX+d, k+ks, j+js, i+is);
  }
};

// Scratch lives for one output. Stream one donor component at a time while retaining
// six Fourier fields for the receivers. No volume-sized array scales with shell count.
struct Work {
  fft::PencilFFT plan;
  const std::int64_t nmodes;
  Cells cells;
  Fluid fluid;
  Derivative grad;
  Modes w[3], b[3], selected, divhat;
  Field in, donor, deriv, divu, adv, tension, dot;
  DvceArray1D<int> shell;
  DvceArray3D<double> rates;
  double norm;

  Work(Mesh *pm, const int lo[3], const int n[3], const double length[3],
       bool host, bool fourier, int nq, int nk) :
      plan(pm, lo, n, host), nmodes(plan.Slab().Size()),
      cells({0, 0, 0, 0}, {pm->pmb_pack->nmb_thispack, pm->mb_indcs.nx3,
                             pm->mb_indcs.nx2, pm->mb_indcs.nx1}),
      fluid{pm->pmb_pack->pmhd->w0, pm->pmb_pack->pmhd->bcc0,
            pm->mb_indcs.is, pm->mb_indcs.js, pm->mb_indcs.ks},
      selected("transfer_selected", nmodes), divhat("transfer_div", nmodes),
      shell("transfer_shell", nmodes), rates("transfer_rates", nq, nk, nchannel) {
    grad.slab = plan.Slab();
    grad.Init(n, length, fourier);
    const double ncells = static_cast<double>(n[0])*n[1]*n[2];
    norm = 1.0/(ncells*ncells);
    for (int d = 0; d < 3; ++d) {
      w[d] = Modes("transfer_w", nmodes);
      b[d] = Modes("transfer_b", nmodes);
    }
    for (Field *v : {&in, &donor, &deriv, &divu, &adv, &tension, &dot}) {
      *v = Field("transfer_work", pm->pmb_pack->nmb_thispack, pm->mb_indcs.nx3,
                 pm->mb_indcs.nx2, pm->mb_indcs.nx1);
    }
  }

  // Sharp logarithmic Fourier filters as in Grete et al. (2021), section 2.2, and
  // Beattie et al. (2025, arXiv:2504.07136), section 8. Resolve the low-k shells
  // down to the fundamental and keep the mean in a separate shell.
  std::vector<int> Shells(const std::vector<double> &upper, const double length[3]) {
    int nk = static_cast<int>(upper.size());
    DvceArray1D<double> edges("transfer_upper", nk);
    auto h = Kokkos::create_mirror_view(edges);
    for (int k = 0; k < nk; ++k) h(k) = upper[k];
    Kokkos::deep_copy(edges, h);
    DvceArray1D<int> used("transfer_occupied", nk);
    const auto bin = shell;
    const auto slab = plan.Slab();
    const double lx = length[0], ly = length[1], lz = length[2];
    const double tol = 16.0*std::numeric_limits<double>::epsilon();
    Kokkos::parallel_for("transfer_shell", fft::FFTPolicy(0, nmodes),
    KOKKOS_LAMBDA(std::int64_t f) {
      int x, y, z;
      slab.Global(f, x, y, z);
      const double kx = x/lx;
      const double ky = (y <= slab.ny/2 ? y : y-slab.ny)/ly;
      const double kz = (z <= slab.nz/2 ? z : z-slab.nz)/lz;
      const double k = Kokkos::sqrt(kx*kx + ky*ky + kz*kz);
      int lower = 0, high = nk-1;
      while (high-lower > 1) {
        const int mid = (high+lower)/2;
        if (k <= edges(mid)*(1.0+tol)) {high = mid;} else {lower = mid;}
      }
      const int s = (x == 0 && y == 0 && z == 0) ? 0 : high;
      bin(f) = s;
      Kokkos::atomic_exchange(&used(s), 1);
    });
    auto u = Kokkos::create_mirror_view_and_copy(HostMemSpace(), used);
    std::vector<int> occupied(u.data(), u.data()+nk);
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, occupied.data(), nk, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    return occupied;
  }

  // Accumulate the Fourier divergence of a vector, one real component at a time.
  void AddDivergence(int d) {
    const auto a = plan.Forward(in);
    const auto D = grad;
    const auto sum = divhat;
    Kokkos::parallel_for("transfer_div", fft::FFTPolicy(0, nmodes),
    KOKKOS_LAMBDA(std::int64_t f) {
      const auto v = D.Apply(f, d, a(f));
      sum(f) = (d == 0) ? v : sum(f) + v;
    });
  }

  // All ranks supply physical cells. Only active FFT ranks own spectral pencils.
  void Save(Field input, Modes dest) {
    const auto a = plan.Forward(input);
    if (nmodes > 0) Kokkos::deep_copy(dest, a);
  }

  void Load(const std::string &block) {
    const auto gas = fluid;
    const auto x = in;
    std::int64_t bad = 0;
    Kokkos::parallel_reduce("transfer_check", cells,
    KOKKOS_LAMBDA(int m, int k, int j, int i, std::int64_t &count) {
      const double rho = gas.Rho(m,k,j,i);
      bool valid = Kokkos::isfinite(rho) && rho > 0.0;
      for (int d = 0; d < 3; ++d) {
        valid = valid && Kokkos::isfinite(gas.U(d,m,k,j,i)) &&
                Kokkos::isfinite(gas.B(d,m,k,j,i));
      }
      if (!valid) ++count;
    }, bad);
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (bad) Fail(block, "requires finite velocity, magnetic field and positive density");
    for (int d = 0; d < 3; ++d) {
      Kokkos::parallel_for("transfer_velocity", cells,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        x(m,k,j,i) = gas.U(d,m,k,j,i);
      });
      AddDivergence(d);
      Kokkos::parallel_for("transfer_sqrt_rho_u", cells,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        x(m,k,j,i) = Kokkos::sqrt(gas.Rho(m,k,j,i))*gas.U(d,m,k,j,i);
      });
      Save(in, w[d]);
      Kokkos::parallel_for("transfer_magnetic", cells,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        x(m,k,j,i) = gas.B(d,m,k,j,i);
      });
      Save(in, b[d]);
    }
    plan.Inverse(divhat, divu);
  }

  // Select a single donor shell, or the full field for a net transfer. Apply a
  // derivative along d if requested. Use the inverse transform of the
  // unweighted half-spectrum here. The conjugate multiplicity enters only in Bin.
  void Select(Modes a, int q, int d, Field target) {
    const auto D = grad;
    const auto bin = shell;
    const auto tmp = selected;
    Kokkos::parallel_for("transfer_select", fft::FFTPolicy(0, nmodes),
    KOKKOS_LAMBDA(std::int64_t f) {
      tmp(f) = (q < 0 || bin(f) == q) ? D.Apply(f, d, a(f)) : fft::Complex(0.0, 0.0);
    });
    plan.Inverse(selected, target);
  }

  // Parseval bins every receiving shell in one pass. The forward FFT is
  // unnormalized. The spatial mean of the product thus requires 1/N^2.
  void Bin(Field rhs, Modes receiver, int row, int channel, int d = -1) {
    const auto a = plan.Forward(rhs);
    const auto D = grad;
    const auto bin = shell;
    const auto sums = rates;
    const auto slab = plan.Slab();
    const double scale = norm;
    Kokkos::parallel_for("transfer_bin", fft::FFTPolicy(0, nmodes),
    KOKKOS_LAMBDA(std::int64_t f) {
      int x, y, z;
      slab.Global(f, x, y, z);
      const auto v = D.Apply(f, d, a(f));
      const auto r = receiver(f);
      const double mult = (x == 0 || (slab.nx%2 == 0 && x == slab.nx/2)) ? 1.0 : 2.0;
      const double value = mult*scale*(v.real()*r.real() + v.imag()*r.imag());
      Kokkos::atomic_add(&sums(row, bin(f), channel), value);
    });
  }

  // Grete et al. (2017, arXiv:1706.06339) and Grete, O'Shea & Beckwith (2021,
  // arXiv:2009.03342), Eqs. (2)-(7). Evaluate both directions of each exchange
  // independently. Keep the divergence of a product intact since discrete
  // derivatives need not satisfy the product rule.
  void Donor(int q) {
    const int row = q < 0 ? 0 : q;
    const auto gas = fluid;
    const auto x = in, v = donor, dv = deriv, a = adv, t = tension;
    const auto du = divu, bb = dot;
    for (int c = 0; c < 3; ++c) {
      for (int magnetic = 0; magnetic <= 1; ++magnetic) {
        const auto field = magnetic ? b[c] : w[c];
        Select(field, q, -1, donor);
        // T_XX^c = -<X_K . X_Q div(u)>/2, X = w or B.
        Kokkos::parallel_for("transfer_compression", cells,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          x(m,k,j,i) = -0.5*v(m,k,j,i)*du(m,k,j,i);
        });
        Bin(in, field, row, magnetic ? BBc : UUc);

        // T_XX^a = -<X_K . (u . grad) X_Q>. For the magnetic donor the same
        // gradient also gives T_BU^T = <w_K . (v_A . grad) B_Q>.
        for (int d = 0; d < 3; ++d) {
          Select(field, q, d, deriv);
          Kokkos::parallel_for("transfer_advection", cells,
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
            const double dx = dv(m,k,j,i);
            const double ua = -gas.U(d,m,k,j,i)*dx;
            a(m,k,j,i) = (d == 0) ? ua : a(m,k,j,i) + ua;
            if (magnetic) {
              const double bt = gas.B(d,m,k,j,i)*dx/Kokkos::sqrt(gas.Rho(m,k,j,i));
              t(m,k,j,i) = (d == 0) ? bt : t(m,k,j,i) + bt;
            } else {
              x(m,k,j,i) = gas.B(d,m,k,j,i)*v(m,k,j,i)/Kokkos::sqrt(gas.Rho(m,k,j,i));
            }
          });
          // T_UB^T = <B_Ki D_j(v_Aj w_Qi)>.
          if (!magnetic) Bin(in, b[c], row, UBT, d);
        }
        Bin(adv, field, row, magnetic ? BBa : UUa);
        if (magnetic) {
          Bin(tension, w[c], row, BUT);
          Kokkos::parallel_for("transfer_B_dot_BQ", cells,
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
            const double term = gas.B(c,m,k,j,i)*v(m,k,j,i);
            bb(m,k,j,i) = (c == 0) ? term : bb(m,k,j,i) + term;
          });
        } else {
          Kokkos::parallel_for("transfer_wQ_over_sqrt_rho", cells,
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
            x(m,k,j,i) = v(m,k,j,i)/Kokkos::sqrt(gas.Rho(m,k,j,i));
          });
          AddDivergence(c);
        }
      }
    }

    // Magnetic pressure: -<B_K . B div(w_Q/sqrt(rho))>/2 and
    // -<w_K . grad(B . B_Q)/sqrt(rho)>/2. Reuse divhat for the latter gradient.
    plan.Inverse(divhat, donor);
    Save(dot, divhat);
    for (int c = 0; c < 3; ++c) {
      Select(divhat, -1, c, deriv);
      Kokkos::parallel_for("transfer_magnetic_pressure", cells,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        x(m,k,j,i) = -0.5*gas.B(c,m,k,j,i)*v(m,k,j,i);
        a(m,k,j,i) = -0.5*dv(m,k,j,i)/Kokkos::sqrt(gas.Rho(m,k,j,i));
      });
      Bin(in, b[c], row, UBP);
      Bin(adv, w[c], row, BUP);
    }
  }
};

}  // namespace transfer

struct TransferOutput::Impl {
  int n[3], shells_per_octave;
  double length[3];
  bool host, full;
  std::string derivative;
  std::vector<double> upper, values;
};

//----------------------------------------------------------------------------------------
//! \brief Validate a whole-volume, periodic Cartesian MHD analysis and set shell edges.

TransferOutput::TransferOutput(ParameterInput *pin, Mesh *pm, OutputParameters op) :
    BaseTypeOutput(pin, pm, op), impl_(new Impl) {
  using transfer::Fail;
  const auto &block = op.block_name;
  auto &cfg = *impl_;
  if (!pm->three_d || pm->multilevel) Fail(block, "requires a uniform 3D mesh");
  for (int f = 0; f < 6; ++f) {
    if (pm->mesh_bcs[f] != BoundaryFlag::periodic) {
      Fail(block, "spherical shells require periodic boundaries on every axis");
    }
  }
  auto *pack = pm->pmb_pack;
  if (pack->pmhd == nullptr || pack->phydro != nullptr || pack->pdyngr != nullptr ||
      pack->pcoord->is_general_relativistic || pack->pcoord->is_special_relativistic) {
    Fail(block, "requires Newtonian single-fluid MHD");
  }
  if (pin->GetOrAddString(block, "mode", "compressible_mhd") != "compressible_mhd" ||
      pin->GetOrAddString(block, "geometry", "spherical") != "spherical") {
    Fail(block, "expected mode=compressible_mhd and geometry=spherical");
  }
  const auto transport = pin->GetOrAddString(block, "transport", "device");
  if (transport != "device" && transport != "host") {
    Fail(block, "transport must be device or host");
  }
  cfg.host = (transport == "host");
  cfg.derivative = pin->GetOrAddString(block, "derivative", "fourier");
  if (cfg.derivative != "centered2" && cfg.derivative != "fourier") {
    Fail(block, "derivative must be centered2 or fourier");
  }
  // Computing all donor rows repeats the transforms for each occupied shell.
  cfg.full = pin->GetOrAddBoolean(block, "full_matrix", false);
  const double density = GetOutputReal(pin, block, "shells_per_octave", 4.0);
  if (density < 1.0 || density > std::numeric_limits<int>::max() ||
      density != std::floor(density)) {
    Fail(block, "shells_per_octave must be a positive integer");
  }
  cfg.shells_per_octave = static_cast<int>(density);

  const auto &ms = pm->mesh_size;
  cfg.n[0] = pm->mesh_indcs.nx1;
  cfg.n[1] = pm->mesh_indcs.nx2;
  cfg.n[2] = pm->mesh_indcs.nx3;
  cfg.length[0] = ms.x1max - ms.x1min;
  cfg.length[1] = ms.x2max - ms.x2min;
  cfg.length[2] = ms.x3max - ms.x3min;
  double corner2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double kd = (cfg.n[d]/2)/cfg.length[d];
    corner2 += kd*kd;
  }
  const double k0 = 1.0/(*std::max_element(cfg.length, cfg.length+3));
  const double octaves = std::log2(std::sqrt(corner2)/k0);
  const double nshell = 2.0 + std::ceil(octaves*cfg.shells_per_octave);
  if (!std::isfinite(nshell) || nshell < 2.0 ||
      nshell*nshell*transfer::nchannel > std::numeric_limits<int>::max()) {
    Fail(block, "invalid box lengths or too many shells for an MPI transfer matrix");
  }
  cfg.upper.push_back(0.0);
  for (int s = 0; s < static_cast<int>(nshell)-1; ++s) {
    cfg.upper.push_back(k0*std::exp2(static_cast<double>(s)/cfg.shells_per_octave));
  }
  const std::string directory = "transfer_" + op.file_id;
  int ready = 1;
  if (global_variable::my_rank == 0 && mkdir(directory.c_str(), 0775) != 0) {
    struct stat info;
    ready = errno == EEXIST && stat(directory.c_str(), &info) == 0 &&
            S_ISDIR(info.st_mode);
  }
#if MPI_PARALLEL_ENABLED
  MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
  if (!ready) Fail(block, "cannot use output directory '" + directory + "'");
}

TransferOutput::~TransferOutput() {
  delete impl_;
}

//----------------------------------------------------------------------------------------

void TransferOutput::LoadOutputData(Mesh *pm) {
  auto &cfg = *impl_;
  const int lo[3] = {0, 0, 0};
  const int nk = static_cast<int>(cfg.upper.size());
  const int nq = cfg.full ? nk : 1;
  transfer::Work work(pm, lo, cfg.n, cfg.length, cfg.host,
                      cfg.derivative == "fourier", nq, nk);
  auto used = work.Shells(cfg.upper, cfg.length);
  work.Load(out_params.block_name);
  for (int q = 0; q < nq; ++q) {
    if (!cfg.full || used[q]) work.Donor(cfg.full ? q : -1);
  }
  auto local = Kokkos::create_mirror_view_and_copy(HostMemSpace(), work.rates);
  cfg.values.assign(local.data(), local.data()+local.size());
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, cfg.values.data(), static_cast<int>(cfg.values.size()),
                MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  for (const double value : cfg.values) {
    if (!std::isfinite(value)) {
      transfer::Fail(out_params.block_name, "nonfinite transfer");
    }
  }
}

//----------------------------------------------------------------------------------------
//! \brief Write rates in code energy density per unit time. In net mode Q=-1 sums
//! all donor scales before the shell projection.

void TransferOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  if (global_variable::my_rank != 0) return;
  const auto &cfg = *impl_;
  const int nk = static_cast<int>(cfg.upper.size());
  std::ostringstream name;
  name << "transfer_" << out_params.file_id << "/" << out_params.file_basename << "."
       << std::setfill('0') << std::setw(5) << out_params.file_number << ".transfer";
  std::ofstream file(name.str());
  if (!file) transfer::Fail(out_params.block_name, "cannot create '" + name.str() + "'");
  file << std::setprecision(std::numeric_limits<double>::max_digits10)
       << "# AthenaK transfer format=1 mode=compressible_mhd geometry=spherical\n"
       << "# time=" << pm->time << " cycle=" << pm->ncycle
       << " file_number=" << out_params.file_number << " full_matrix=" << cfg.full
       << " shells_per_octave=" << cfg.shells_per_octave << " nshell=" << nk << "\n"
       << "# cells=" << cfg.n[0] << "," << cfg.n[1] << "," << cfg.n[2]
       << " length=" << cfg.length[0] << "," << cfg.length[1] << "," << cfg.length[2]
       << " derivative=" << cfg.derivative << " magnetic_field=cell_centered\n"
       << "# k=cycles_per_length shells=(lo,hi] DC=0 Q=donor K=receiver"
       << " rate=energy_per_volume_per_time positive=receiver_gain\n"
       << "# Q K q_lo q_hi k_lo k_hi UUa UUc BBa BBc UBT BUT UBP BUP\n";
  for (int r = 0; r < (cfg.full ? nk : 1); ++r) {
    const int q = cfg.full ? r : -1;
    for (int k = 0; k < nk; ++k) {
      file << q << ' ' << k << ' ' << (q <= 0 ? 0.0 : cfg.upper[q-1]) << ' '
           << (q < 0 ? cfg.upper.back() : cfg.upper[q]) << ' '
           << (k == 0 ? 0.0 : cfg.upper[k-1]) << ' ' << cfg.upper[k];
      for (int c = 0; c < transfer::nchannel; ++c) {
        file << ' ' << cfg.values[(r*nk+k)*transfer::nchannel+c];
      }
      file << '\n';
    }
  }
  file.close();
  if (!file) transfer::Fail(out_params.block_name, "cannot write '" + name.str() + "'");
}
