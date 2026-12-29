// Study 03c. Simultaneous GD inside the invariant subspace, not the full network.
// Each sign quartet contributes two distinct modes, each with multiplicity two.
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

struct Neuron {
    double a, u, z;
    double phi, du, dz;
};

// Small positive z are particularly common in the shrinking-gap runs.
// For |z| <= 1/64 the degree-nine Taylor remainder is below 1e-19.
double small_tanh(double z) {
    if (std::abs(z)>1./64.) return std::tanh(z);
    const double s=z*z;
    return z*(1.+s*(-1./3.+s*(2./15.+s*(-17./315.+s*(62./2835.)))));
}

long long fit(std::vector<Neuron>& units, const double delta) {
    const double inv_root = 1. / std::sqrt(2.*units.size());
    const double c2 = 1.-delta*delta;
    const double target = 1.-std::sqrt(.05);
    bool aligned = false;
    for (long long k=0; k<=200000000; ++k) {
        double f=0.;
        if (aligned) {
            for (auto& x: units) {
                x.phi=small_tanh(x.z);
                f+=x.a*x.phi;
            }
        } else {
            for (auto& x: units) {
                if (x.u==0.) {
                    x.phi=small_tanh(x.z);
                    x.du=0.;
                    x.dz=1.-x.phi*x.phi;
                    f+=x.a*x.phi;
                    continue;
                }
                const double hi=std::tanh(x.z+x.u), lo=std::tanh(x.z-x.u);
                x.phi=.5*(hi+lo);
                x.du=.5*(lo*lo-hi*hi);
                x.dz=1.-.5*(lo*lo+hi*hi);
                f+=x.a*x.phi;
            }
        }
        f*=2.*inv_root;
        if (f>=target) return k;
        const double dtau=.1*(1.-f)*inv_root;
        const double dzscale=dtau*delta*delta;
        if (aligned) {
            for (auto& x: units) {
                x.z+=dzscale*x.a*(1.-x.phi*x.phi);
                x.a+=dtau*x.phi;
            }
        } else {
            aligned=true;
            for (auto& x: units) {
                x.u+=dtau*c2*x.a*x.du;
                x.z+=dzscale*x.a*x.dz;
                x.a+=dtau*x.phi;
                // The contrast and its z derivative are even in u. The first
                // omitted terms at this cutoff have order 1e-28, below roundoff.
                if (std::abs(x.u)<1.e-14) x.u=0.;
                else aligned=false;
            }
        }
    }
    return -1;
}

int main() {
    int m;
    double delta;
    while (std::cin >> m >> delta) {
        std::vector<Neuron> units(m/2);
        for (auto& x: units) {
            x.a=0.;
            std::cin >> x.u >> x.z;
        }
        std::cout << fit(units,delta) << std::endl;
    }
}
