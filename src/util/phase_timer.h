#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <memory>
#include <vector>

namespace amber::timing {
using Clock = std::chrono::steady_clock;
// Merge overlapping worker intervals: phase time is occupied wall time, never
// the sum of concurrent worker times. Phases may themselves overlap.
struct Recorder {
  using Span=std::pair<Clock::time_point,Clock::time_point>;
  struct Shard {std::map<std::string,std::vector<Span>> spans;};
  inline static std::atomic<uint64_t> generation{0};
  const uint64_t id=++generation;
  std::mutex mutex;
  std::vector<std::shared_ptr<Shard>> shards;
  void add(const std::string& name,Clock::time_point begin,Clock::time_point end) {
    thread_local uint64_t registered=0;
    thread_local std::shared_ptr<Shard> local;
    if(registered!=id){
      local=std::make_shared<Shard>();registered=id;
      std::lock_guard<std::mutex> lock(mutex);shards.push_back(local);
    }
    auto& spans=local->spans[name];
    while(!spans.empty()&&spans.back().second>=begin){begin=std::min(begin,spans.back().first);spans.pop_back();}
    spans.emplace_back(begin,end);
  }
  // Called only after all workers have joined.
  void write(const std::filesystem::path& path) {
    std::lock_guard<std::mutex> lock(mutex);
    std::map<std::string,std::vector<Span>> spans;
    for(auto& shard:shards)for(auto& [name,v]:shard->spans){auto& dest=spans[name];dest.insert(dest.end(),v.begin(),v.end());}
    std::ofstream out(path);out.exceptions(std::ios::badbit|std::ios::failbit);
    out << "phase\tms\n";
    for(auto& [name,v]:spans) {
      std::sort(v.begin(),v.end());
      Clock::duration total{};auto begin=v.front().first,end=v.front().second;
      for(size_t i=1;i<v.size();++i)if(v[i].first<=end)end=std::max(end,v[i].second);
        else{total+=end-begin;begin=v[i].first;end=v[i].second;}
      total+=end-begin;
      auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(total).count();
      out<<name<<'\t'<<ms<<'\n';std::cerr<<"phase="<<name<<" ms="<<ms<<'\n';
    }
  }
};
inline Recorder* active=nullptr;
struct Phase {
  Recorder* recorder;std::string name;Clock::time_point begin;
  explicit Phase(std::string n):recorder(active),name(std::move(n)),begin(recorder?Clock::now():Clock::time_point{}){}
  ~Phase(){stop();}
  void stop(){if(recorder){recorder->add(name,begin,Clock::now());recorder=nullptr;}}
};
struct Session {
  Recorder recorder;Recorder* previous;
  explicit Session(bool enabled=true):previous(active){if(enabled)active=&recorder;}
  ~Session(){active=previous;}
};
}
