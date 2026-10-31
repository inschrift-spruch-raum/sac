#include "mixer.h"
#include "domain.h"
#include "model.h"
#include <algorithm>

LogMixer::LogMixer(int n,InitType type)
:x(n),w(n),pd(0),n(n)
{
  if (n && type==InitType::Uniform)
    for (auto &weight:w)
      weight=BM::WSCALE/n;
};

int LogMixer::Predict(std::span<const int>p)
{
  for (int i=0;i<n;i++)
    x[i]=myDomain.Fwd(p[i]);

  const int pl=dot(x,w);
  return (pd=myDomain.Inv(pl));
}

void LogMixer::Update(int bit,int rate)
{
  int err=(bit<<BM::PBITS)-pd;
  for (int i=0;i<n;i++)
  {
    int dw=idiv_signed(int64_t(x[i])*err*rate,BM::USHIFT);
    w[i]=std::clamp(w[i]+dw,-BM::WRANGE,BM::WRANGE-1);
  }
};
