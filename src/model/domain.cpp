#include <cstdio>
#include <cmath>

#include <algorithm>
#include "domain.h"

LogDomain::LogDomain()
{
  for (int i=0;i<BM::PSCALE;i++)
  {
    double f=std::max(i,1)/(double)BM::PSCALE;
    double q=std::log(f / (1.0-f))*BM::LSCALE;
    FwdTbl[i]=(int)std::round(q);
  };
  fmin=FwdTbl[0];
  fmax=FwdTbl[BM::PSCALE-1];
  for (int i=BM::DMIN;i<=BM::DMAX;i++)
  {
    double q=BM::PSCALE/(1.0+exp(-double(i)/double(BM::LSCALE)));
    InvTbl[i-BM::DMIN]=std::clamp(static_cast<int>(std::lround(q)),1,BM::PSCALEm);
  };
}

void LogDomain::Check()
{
  using namespace BM;
  int sum=0;
  for (int i=0;i<BM::PSCALE;i++)
  {
    int p=Inv(Fwd(i));
    sum+=(p-i)*(p-i);
  }
  printf(" mse: %0.4f\n",double(sum)/double(BM::PSCALE));
}
