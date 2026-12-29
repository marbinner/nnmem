// Study 03. Step the original 2-4-1 network. No use of the flow reduction.
// Compile with a C++17 compiler, without fast-math or contraction.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

using Four = std::array<double, 4>;

struct Result {
    int steps;
    double max_side; // largest absolute prediction orthogonal to the label pattern
    double mse;
};

double reduce(const Four& z, bool tree) {
    if (tree) return (z[0]+z[1])+(z[2]+z[3]);
    return ((z[0]+z[1])+z[2])+z[3];
}

Result fit(double delta, double bias, double p0, double q0, bool flip,
           bool tree, double perturb, double eta, int cap) {
    const double c = std::sqrt(1 - delta*delta);
    const double s = flip ? -1. : 1.;
    Four p{p0+perturb, -p0, p0, -p0}, q{q0, q0, -q0, -q0}, a{};
    Four h0{}, h1{}, z0{}, z1{};
    double worst=0;
    for (int t=0; ; ++t) {
        for (int j=0; j<4; ++j) {
            h0[j] = std::tanh(c*p[j]+delta*q[j]+bias);
            h1[j] = std::tanh(s*(c*p[j]-delta*q[j])+bias);
            z0[j] = a[j]*h0[j];
            z1[j] = a[j]*h1[j];
        }
        const double f0 = reduce(z0,tree)*.5, f1 = reduce(z1,tree)*.5;
        const double e0 = f0-1., e1=f1+s;
        const double mse = .5*(e0*e0 + e1*e1);
        worst=std::max(worst, .5*std::abs(f0+s*f1));
        if (mse<=.05) return {t,worst,mse};
        if (t>=cap || !std::isfinite(mse)) return {-1,worst,mse};
        for (int j=0; j<4; ++j) {
            const double d0=e0*(1.-h0[j]*h0[j]);
            const double d1=s*e1*(1.-h1[j]*h1[j]);
            p[j] -= .25*eta*a[j]*c*(d0+d1);
            q[j] -= .25*eta*a[j]*delta*(d0-d1);
            a[j] -= .25*eta*(e0*h0[j]+e1*h1[j]);
        }
    }
}

int main() {
    double delta,bias,p,q,perturb,eta;
    int flip,tree,cap;
    std::cout<<std::setprecision(12);
    while (std::cin>>delta>>bias>>p>>q>>flip>>tree>>perturb>>eta>>cap) {
        auto r=fit(delta,bias,p,q,flip,tree,perturb,eta,cap);
        std::cout<<r.steps<<' '<<r.max_side<<' '<<r.mse<<'\n';
    }
}
