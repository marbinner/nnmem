// Study 10c. Both matrices are updated simultaneously on every step.
// Inputs include the bias as their last coordinate. ReLU uses a strict gate.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using vec = std::vector<double>;

double squared(const vec& a) {
    double z=0;
    for (double u:a) z+=u*u;
    return z;
}

int main(){
    int m,adaptive;
    long long cap;
    double initial;
    if (!(std::cin>>m>>adaptive>>cap>>initial)) return 1;
    vec x(m*m), y(2*m), w(m*m), v(2*m,0.), dw(m*m), dv(2*m), z(m);
    for (auto &a:x) std::cin>>a;
    for (auto &a:y) std::cin>>a;
    for (auto &a:w) std::cin>>a;
    if (!std::cin) return 2;
    long long hit=-1;
    double elapsed=0;
    for(long long t=0;t<=cap;++t){
        std::fill(dw.begin(),dw.end(),0.);
        std::fill(dv.begin(),dv.end(),0.);
        double error=0;
        for(int i=0;i<m;++i){
            double e=-y[2*i], f=-y[2*i+1];
            for(int h=0;h<m;++h){
                double a=0;
                for(int j=0;j<m;++j) a+=x[i*m+j]*w[h*m+j];
                z[h]=std::max(0.,a);
                e+=v[2*h]*z[h];
                f+=v[2*h+1]*z[h];
            }
            error+=e*e+f*f;
            for(int h=0;h<m;++h) if(z[h]>0.){
                dv[2*h]+=e*z[h];
                dv[2*h+1]+=f*z[h];
                const double factor=e*v[2*h]+f*v[2*h+1];
                for(int j=0;j<m;++j) dw[h*m+j]+=factor*x[i*m+j];
            }
        }
        if(!std::isfinite(error)) return 3;
        if(error<=1./16. && hit<0) hit=t;
        if((hit>=0 && adaptive>=0) || t==cap){
            std::cout<<std::setprecision(17)<<t<<" "<<hit<<" "<<elapsed<<" "<<error/m;
            for(double a:w) std::cout<<" "<<a;
            for(double a:v) std::cout<<" "<<a;
            std::cout<<"\n";
            return 0;
        }
        // A negative flag requests a fixed budget. Its magnitude selects the rule.
        const bool vary=adaptive==1 || adaptive==-1;
        const double scale=vary?std::max(initial,squared(v)+squared(w)):initial;
        const double rate=1./(8*m*scale);
        elapsed+=rate;
        for(int j=0;j<m*m;++j) w[j]-=(rate/m)*dw[j];
        for(int j=0;j<2*m;++j) v[j]-=(rate/m)*dv[j];
    }
    return 4;
}
