#include "studio_route_trace.h"

#include "table_abi.h"

#include <algorithm>
#include <array>
#include <deque>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace studio {
namespace {

using Point = std::tuple<int,int,int>; // canvas, module, contact
using TableStage = std::tuple<int,int,int>; // canvas, module, row (-1 for a table-level contact)
constexpr int no_hop = -1;

struct Arc {
    Point next;
    int hop{no_hop};
    bool tool{};
};

struct Canvas {
    NodusHeadlessGraph* graph;
    std::string name;
    int parent, holder, row;
    std::vector<std::string> modules;
    std::map<std::pair<int,int>,std::string> port_names;
};

struct RouteGraph {
    std::vector<Canvas> canvases;
    std::map<Point,std::vector<Arc>> forward, backward;
    std::vector<RouteTrace::Hop> hops;

    void link(Point from,Point to,int index=no_hop,bool tool=false) {
        forward[from].push_back({to,index,tool});
        backward[to].push_back({from,index,tool});
    }

    void collect(NodusHeadlessGraph* graph,std::string name,int parent=-1,int holder=-1,int row=-1) {
        if (!graph || std::ranges::any_of(canvases,[&](const auto& c) { return c.graph==graph; })) return;
        const int id=static_cast<int>(canvases.size());
        const int count=nodus_headless_get_module_count(graph);
        canvases.push_back({graph,std::move(name),parent,holder,row,{},{}});
        for (int module=0;module<count;++module) {
            GP_CanvasModuleDesc desc{};
            nodus_headless_get_module_desc(graph,module,&desc);
            canvases[id].modules.emplace_back(desc.label[0] ? desc.label : "#"+std::to_string(module));
            const int rows=nodus_headless_get_module_row_count(graph,module);
            for (int r=0;r<rows;++r) {
                if (auto* child=nodus_headless_row_canvas(graph,module,r)) {
                    auto title=canvases[id].name+" / "+canvases[id].modules[module];
                    collect(child,std::move(title),id,module,r);
                }
            }
        }
    }

    void boundaries() {
        for (int id=0;id<int(canvases.size());++id) {
            auto& canvas=canvases[id];
            const int root=nodus_headless_canvas_root_module(canvas.graph);
            const int count=nodus_headless_canvas_port_count(canvas.graph);
            int port=0;
            for (int ordinal=0;ordinal<count;++ordinal) {
                char name[128]{};
                int32_t direction{}, contact{}, up{};
                if (!nodus_headless_canvas_port_at(canvas.graph,ordinal,name,sizeof(name),&direction,&contact,&up))
                    continue;
                canvas.port_names[{root,contact}]=name;
                if (canvas.parent<0 || direction==GP_CANVAS_PORT_HOOK || port>=GP_CANVAS_ROW_PORT_STRIDE-1)
                    continue;
                const int parent_contact=GP_CANVAS_ROW_PORT_CONTACT_BASE+canvas.row*GP_CANVAS_ROW_PORT_STRIDE+port++;
                canvases[canvas.parent].port_names[{canvas.holder,parent_contact}]=name;
                const Point inner{id,root,contact}, outer{canvas.parent,canvas.holder,parent_contact};
                if (direction==GP_CANVAS_PORT_IN) link(outer,inner);
                else if (direction==GP_CANVAS_PORT_OUT) link(inner,outer);
            }
        }
    }

    std::string label(Point point) const {
        const auto [id,module,contact]=point;
        const auto& canvas=canvases[id];
        const auto name=canvas.port_names.find({module,contact});
        std::string result=canvas.name;
        if (module!=nodus_headless_canvas_root_module(canvas.graph))
            result+=" / "+canvas.modules.at(module);
        if (name!=canvas.port_names.end()) return result+" : "+name->second;
        if (contact>=GP_CANVAS_ROW_PORT_CONTACT_BASE) {
            const int offset=contact-GP_CANVAS_ROW_PORT_CONTACT_BASE;
            return result+" : row "+std::to_string(offset/GP_CANVAS_ROW_PORT_STRIDE)+
                   " port "+std::to_string(offset%GP_CANVAS_ROW_PORT_STRIDE);
        }
        return result+" : contact "+std::to_string(contact);
    }

    void edges() {
        std::map<TableStage,std::pair<std::vector<Point>,std::vector<Point>>> tools;
        const auto stage_terminal=[&](Point point,bool output) {
            const auto [id,module,contact]=point;
            const auto& canvas=canvases[id];
            if (module==nodus_headless_canvas_root_module(canvas.graph) ||
                canvas.port_names.contains({module,contact})) return;
            const int row=contact>=GP_CANVAS_ROW_PORT_CONTACT_BASE ?
                (contact-GP_CANVAS_ROW_PORT_CONTACT_BASE)/GP_CANVAS_ROW_PORT_STRIDE : -1;
            if (row>=0 && nodus_headless_row_canvas(canvas.graph,module,row)) return;
            auto& [in,out]=tools[{id,module,row}];
            (output ? out : in).push_back(point);
        };
        for (int id=0;id<int(canvases.size());++id) {
            auto* graph=canvases[id].graph;
            for (int index=0;index<nodus_headless_get_edge_count(graph);++index) {
                GP_CanvasEdgeDesc edge{};
                int32_t type{};
                if (!nodus_headless_get_edge(graph,index,&edge,&type)) continue;
                const Point a{id,edge.a_module,edge.a_contact_idx}, b{id,edge.b_module,edge.b_contact_idx};
                if (edge.a_module<0 || edge.b_module<0 ||
                    std::size_t(edge.a_module)>=canvases[id].modules.size() ||
                    std::size_t(edge.b_module)>=canvases[id].modules.size()) continue;
                NodusHeadlessFifoConfig config{};
                nodus_headless_get_edge_fifo_config(graph,index,&config);
                RouteTrace::Hop hop{graph,index,0,label(a),label(b)};
                nodus_headless_get_module_exec_mode(graph,edge.a_module,&hop.from_mode);
                nodus_headless_get_module_exec_mode(graph,edge.b_module,&hop.to_mode);
                hop.capacity=config.slots;
                link(a,b,static_cast<int>(hops.size()));
                hops.push_back(std::move(hop));
                stage_terminal(a,true);
                stage_terminal(b,false);
            }
        }
        for (const auto& [stage,ports] : tools) {
            const auto [id,module,row]=stage;
            const Point pass{id,module,-2-row};
            for (const auto& input : ports.first) link(input,pass,no_hop,true);
            for (const auto& output : ports.second) link(pass,output);
        }
    }
};

}

RouteTrace::RouteTrace(NodusHeadlessGraph* root,NodusHeadlessGraph* selected,int index,bool edge) {
    RouteGraph graph;
    graph.collect(root,"House");
    const auto canvas=std::ranges::find_if(graph.canvases,[&](const auto& entry) { return entry.graph==selected; });
    if (canvas==graph.canvases.end() || index<0) return;
    const int id=static_cast<int>(canvas-graph.canvases.begin());
    graph.boundaries();
    graph.edges();

    std::vector<Point> from,to;
    int seed_edge=no_hop;
    if (edge) {
        GP_CanvasEdgeDesc seed{};
        int32_t type{};
        if (!nodus_headless_get_edge(selected,index,&seed,&type)) return;
        for (int i=0;i<int(graph.hops.size());++i) {
            const auto& hop=graph.hops[i];
            if (hop.graph!=selected || hop.edge!=index) continue;
            seed_edge=i;
            origin_=hop.from+" > "+hop.to;
            from.emplace_back(id,seed.a_module,seed.a_contact_idx);
            to.emplace_back(id,seed.b_module,seed.b_contact_idx);
            break;
        }
    } else {
        if (index>=int(canvas->modules.size())) return;
        origin_=canvas->name+" / "+canvas->modules[index];
        for (const auto& [point,arcs] : graph.backward)
            if (std::get<0>(point)==id && std::get<1>(point)==index) from.push_back(point);
        for (const auto& [point,arcs] : graph.forward)
            if (std::get<0>(point)==id && std::get<1>(point)==index) to.push_back(point);
    }

    std::map<int,std::size_t> included;
    const auto add=[&](int i,int direction,bool tool) {
        auto [where,inserted]=included.emplace(i,hops_.size());
        if (inserted) {
            auto hop=graph.hops[i];
            hop.direction=direction;
            hop.via_tool=tool;
            hops_.push_back(std::move(hop));
        } else if (i!=seed_edge) {
            auto& hop=hops_[where->second];
            if (hop.direction!=direction) hop.direction=2;
            hop.via_tool=hop.via_tool && tool;
        }
    };
    const auto walk=[&](const auto& arcs,const auto& seeds,int direction) {
        std::map<Point,bool> visited;
        std::deque<std::pair<Point,bool>> pending;
        for (const auto& point : seeds) pending.emplace_back(point,false);
        while (!pending.empty()) {
            const auto [point,tool]=pending.front();
            pending.pop_front();
            auto [seen,first]=visited.emplace(point,tool);
            if (!first && (!seen->second || tool)) continue;
            seen->second=tool;
            const auto next=arcs.find(point);
            if (next==arcs.end()) continue;
            for (const auto& arc : next->second) {
                if (arc.hop==seed_edge && seed_edge!=no_hop) continue;
                const bool crossed=tool || arc.tool;
                if (arc.hop!=no_hop) add(arc.hop,direction,crossed);
                pending.emplace_back(arc.next,crossed);
            }
        }
    };
    if (seed_edge!=no_hop) add(seed_edge,0,false);
    walk(graph.backward,from,-1);
    walk(graph.forward,to,1);

    std::map<NodusHeadlessGraph*,std::vector<std::size_t>> grouped;
    for (std::size_t i=0;i<hops_.size();++i)
        if (hops_[i].capacity>0) grouped[hops_[i].graph].push_back(i);
    for (auto& [owner,indices] : grouped) {
        std::vector<int32_t> edges;
        for (const auto i : indices) edges.push_back(hops_[i].edge);
        const auto group=nodus_headless_meta_create(owner,edges.data(),static_cast<int32_t>(edges.size()),0);
        if (group) observers_.push_back({owner,group,std::move(indices),{}});
    }
}

RouteTrace::~RouteTrace() {
    for (const auto& observer : observers_) nodus_headless_meta_destroy(observer.graph,observer.group);
}

bool RouteTrace::sample() {
    for (auto& observer : observers_) {
        const auto count=observer.hops.size();
        std::vector<std::uint64_t> snapshot(GP_META_SNAPSHOT_HEADER_WORDS+count*GP_META_RECORD_WORDS);
        if (nodus_headless_meta_snapshot(observer.graph,observer.group,snapshot.data(),
                                        static_cast<int32_t>(snapshot.size()))!=snapshot.size()) continue;
        for (std::size_t i=0;i<count;++i) {
            const auto offset=GP_META_SNAPSHOT_HEADER_WORDS+i*GP_META_RECORD_WORDS;
            const auto* record=snapshot.data()+offset;
            if (record[GP_META_REC_FLAGS]&GP_META_FLAG_LOST) return false;
            if (!(record[GP_META_REC_FLAGS]&GP_META_FLAG_CONFIGURED)) continue;
            auto& hop=hops_[observer.hops[i]];
            hop.occupancy=record[GP_META_REC_OCCUPANCY];
            hop.writes=record[GP_META_REC_WRITE_SEQ];
            hop.reads=record[GP_META_REC_READ_SEQ];
            hop.refused=record[GP_META_REC_REFUSED_TOTAL];
            if (observer.previous.empty()) continue;
            const auto* prior=observer.previous.data()+offset;
            const auto time=record[GP_META_REC_TIME_NS], then=prior[GP_META_REC_TIME_NS];
            if (time<=then) continue;
            const auto scale=1e9/double(time-then);
            if (*hop.writes>=prior[GP_META_REC_WRITE_SEQ])
                hop.writes_per_second=double(*hop.writes-prior[GP_META_REC_WRITE_SEQ])*scale;
            if ((record[GP_META_REC_FLAGS]&GP_META_FLAG_READERS) && *hop.reads>=prior[GP_META_REC_READ_SEQ])
                hop.reads_per_second=double(*hop.reads-prior[GP_META_REC_READ_SEQ])*scale;
        }
        observer.previous=std::move(snapshot);
    }
    return true;
}
}
