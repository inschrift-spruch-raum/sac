#pragma once

#include "model.h"
#include <cstdint>

static class LogDomain {
  public:
    int fmin,fmax;
    LogDomain();
    inline int Fwd(int p) const
    {
       return FwdTbl[p];
    }
    inline std::int32_t Inv(std::int32_t x) const
    {
       if (x<BM::DMIN) return 1;
       else if (x>BM::DMAX) return BM::PSCALEm;
       else return InvTbl[x-BM::DMIN];
    }
    void Check();
  private:
    std::int16_t FwdTbl[BM::PSCALE];
    std::int16_t InvTbl[BM::DSCALE];
};

inline LogDomain myDomain;

