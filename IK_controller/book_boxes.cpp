// Book OBB versus a conservative hierarchy of link-local boxes.
// Triangles crossing a split plane are clipped on BOTH sides. No vertex sampling.
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
using namespace std;
using V = array<double,3>;
using Triangle = array<V,3>;
struct Node { V c,h; int left=-1,right=-1; };
static V add(V a,V b,double k=1) { for(int i=0;i<3;i++)a[i]+=k*b[i];return a; }
static double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
static void clip(const Triangle&t,int d,double m,int sign,vector<Triangle>&out){
    V p[6];int n=0;
    for(int i=0;i<3;i++){
        V a=t[i],b=t[(i+1)%3];
        double x=(a[d]-m)*sign,y=(b[d]-m)*sign;
        if(x>=0)p[n++]=a;
        if((x<0 && y>0)||(y<0 && x>0)){
            V s=add(a,add(b,a,-1),x/(x-y)); s[d]=m;p[n++]=s;
        }
    }
    for(int j=2;j<n;j++)out.push_back({p[0],p[j-1],p[j]});
}
struct Tree{
    vector<Node> a; int leaves=0;
    int fit(const vector<Triangle>&v,double step){
        V lo=v[0][0],hi=lo;
        for(const auto&t:v)for(auto p:t)for(int j=0;j<3;j++){lo[j]=min(lo[j],p[j]);hi[j]=max(hi[j],p[j]);}
        Node node;int axis=0;
        for(int j=0;j<3;j++){
            node.c[j]=(lo[j]+hi[j])*.5;node.h[j]=(hi[j]-lo[j])*.5+1e-8;
            if(node.h[j]>node.h[axis])axis=j;
        }
        int i=a.size();a.push_back(node);
        if(2*node.h[axis]<=step+1e-7){leaves++;return i;}
        double m=node.c[axis];vector<Triangle> l,r;
        for(const auto&t:v){
            double mn=min({t[0][axis],t[1][axis],t[2][axis]});
            double mx=max({t[0][axis],t[1][axis],t[2][axis]});
            if(mx<=m)l.push_back(t);
            else if(mn>=m)r.push_back(t);
            else{clip(t,axis,m,-1,l);clip(t,axis,m,1,r);}
        }
        int L=fit(l,step),R=fit(r,step);
        a[i].left=L;a[i].right=R;
        return i;
    }
};
extern "C" Tree* build_tree(const double*points,int count,double resolution,int*total){
    if(!points||count<1||resolution<.0001)return nullptr;
    vector<Triangle> v(count);
    for(auto&t:v)for(auto&x:t)for(auto&y:x)y=*points++;
    Tree* tree=new Tree;
    tree->fit(v,resolution);*total=tree->leaves;return tree;
}
extern "C" void free_tree(Tree*t){delete t;}
struct Box{ V o,r; V col[3]; };
static Box world(const double*M,V h,V off){
    Box b;
    for(int j=0;j<3;j++){
        b.o[j]=M[4*j+3];b.r[j]=0;
        for(int k=0;k<3;k++){
            double x=M[4*j+k];b.col[k][j]=x;b.o[j]+=x*off[k];b.r[j]+=abs(x)*h[k];
        }
    }
    return b;
}
struct Test{
    V origin,unit[15],mag[15];double span[15];int count=0;
    Test(const double*M, const Box&b,V h){
        V p={M[3],M[7],M[11]};
        V basis[3]={{1,0,0},{0,1,0},{0,0,1}},rot[3];
        for(int j=0;j<3;j++){
            V col={M[j],M[j+4],M[j+8]};
            origin[j]=dot(col,add(b.o,p,-1));
            for(int k=0;k<3;k++)rot[k][j]=dot(col,b.col[k]);
        }
        auto append=[&](V v){
            double n=sqrt(dot(v,v));if(n<1e-10)return;
            for(int j=0;j<3;j++){v[j]/=n;mag[count][j]=abs(v[j]);}
            unit[count]=v;span[count]=0;
            for(int k=0;k<3;k++)span[count]+=h[k]*abs(dot(rot[k],v));
            count++;
        };
        for(auto u:basis)append(u);
        for(auto u:rot)append(u);
        for(auto u:basis)for(auto v:rot)append(cross(u,v));
    }
    void visit(const Tree&t,int i,double&best)const{
        const Node&n=t.a[i];V d=add(n.c,origin,-1);
        double sep=-1e20;
        for(int j=0;j<count;j++){
            double gap=abs(dot(unit[j],d))-span[j]-dot(mag[j],n.h);
            if(gap>=best)return;
            sep=max(sep,gap);
        }
        if(n.left<0){best=min(best,sep);return;}
        visit(t,n.left,best);visit(t,n.right,best);
    }
};
// Each row returns the minimum separating-axis lower bound, truncated at cutoff.
// motion contains outward displacement bounds for the links and moving book.
extern "C" void evaluate(Tree**trees,int nl,int nb,int n,const double*poses,const double*fixed,
    const double*halves,int target,const double*book,const double*motion,double cutoff,double*result){
    vector<Box> scene(nb);vector<V> half(nb);
    for(int j=0;j<nb;j++){
        copy(halves+3*j,halves+3*j+3,half[j].begin());
        scene[j]=world(fixed+j*16,half[j],{0,0,half[j][2]});
    }
    for(int row=0;row<n;row++){
        double best=cutoff;int arm=-1,other=-1;
        if(target>=0)scene[target]=world(book+row*16,half[target],{0,0,half[target][2]});
        for(int i=0;i<nl;i++){
            const Node&root=trees[i]->a[0];
            const double*M=poses+16*(row*nl+i);
            Box a=world(M,root.h,root.c);
            for(int j=0;j<nb;j++){
                auto&b=scene[j];double delta=motion[i]+(j==target?motion[nl]:0);
                double thresh=best+delta;
                if(abs(a.o[0]-b.o[0])>=a.r[0]+b.r[0]+thresh ||
                   abs(a.o[1]-b.o[1])>=a.r[1]+b.r[1]+thresh ||
                   abs(a.o[2]-b.o[2])>=a.r[2]+b.r[2]+thresh)continue;
                Test test(M,b,half[j]);double dist=thresh;
                test.visit(*trees[i],0,dist);
                if(dist<thresh){arm=i;other=j;best=dist-delta;}
            }
        }
        result[0]=best;result[1]=arm;result[2]=other;result+=3;motion+=nl+1;
    }
}
