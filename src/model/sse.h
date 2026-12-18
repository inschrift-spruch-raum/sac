#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "counter.h"
#include "domain.h"

// Maps a paq8-state to a probability
class HistProbMapping
{
  public:
    HistProbMapping()
    {
      for (int i=0;i<StateProb::StateCount;i++)
        Map[i].p1=StateProb::GetP1(static_cast<StateProb::State>(i));
    };
    int p1(StateProb::State state)
    {
       st=state;
       return Map[state].p1;
    }
    void Update(int bit,int limit)
    {
       Map[st].update(bit,limit);
    }
  protected:
    StateProb::State st=0;
    std::array<LinearCounterLimit,StateProb::StateCount> Map{};
};

template <int N>
class SSENL
{
  static_assert(N > 1);
  public:
    int tscale,xscale;
    std::uint16_t p_quant;
    SSENL(float fscale=1.0)
    {
      tscale=std::max(1,static_cast<int>(std::lround(fscale*myDomain.fmax)));
      xscale=std::max(1,(2*tscale)/(N-1));
      if ((2*tscale/xscale)>=N)
        throw std::invalid_argument("SSENL: range too small for spacing");

      for (int i=0;i<=N;i++)
      {
         int x=myDomain.Inv(i*xscale-tscale);
         Map[0][i].p1=x;
         Map[1][i].p1=x;
      }
    };
    int Predict(int p1)
    {
       int pq=std::clamp(myDomain.Fwd(p1)+tscale,0,2*tscale);

       p_quant=pq/xscale;
       int p_mod=pq-(p_quant*xscale);

       int pl=Map[lb][p_quant].p1;
       int ph=Map[lb][p_quant+1].p1;

       int px=(pl*(xscale-p_mod)+ph*p_mod)/xscale;
       return std::clamp(px,1,BM::PSCALEm);
    };
    void Update(int bit,int rate,bool updlb=true)
    {
       Map[lb][p_quant].update(bit,rate);
       Map[lb][p_quant+1].update(bit,rate);
       if (updlb) lb=bit;
    };
  protected:
    LinearCounterLimit Map[2][N+1];
    std::uint8_t lb=0;
};
