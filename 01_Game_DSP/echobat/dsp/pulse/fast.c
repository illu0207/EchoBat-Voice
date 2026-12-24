/* EchoBat CPU kernels. Inputs are immutable. Each invocation owns its output. */
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* A split uses a feature index and two absolute child indices. A leaf
   stores its contribution in 'value' and has no children. */
typedef struct {
    double value;
    int32_t feature, left, right, missing;
} Node;

#define FOREST(FUNC,TYPE) \
API void FUNC(int n,int d,int classes,int trees,const Node *nodes, \
              const int32_t *roots,const TYPE *x,double *out) { \
    for(int row=0;row<n;row++,x+=d,out+=classes){ \
        for(int t=0;t<trees;t+=classes){ \
            for(int c=0;c<classes;c++){ \
                const Node *node=nodes+roots[t+c]; \
                while(node->feature>=0){ \
                    const double v=x[node->feature]; \
                    const int l=(v<=node->value || (v!=v && node->missing)); \
                    node=nodes+(l ? node->left : node->right); \
                } \
                out[c]+=node->value; \
            } \
        } \
    } \
}
FOREST(forest_i8,int8_t)
FOREST(forest_f64,double)

/* Independent short waveform correlations. Boundary treatment matches
   scipy.signal.correlate(..., mode='same'/'valid', method='direct'). */
API void correlations(int rows,int len,int span,int pad,double floor,
                      const double *input,const double *refs,double *output){
    int size=len-span+1+2*pad;
    for(int i=0;i<rows;i++,input+=len,refs+=span,output+=size){
        double power=0.;
        for(int j=0;j<span;j++)power+=refs[j]*refs[j];
        for(int pos=0;pos<size;pos++){
            int off=pos-pad;
            int start=off<0?-off:0;
            int end=off+span>len?len-off:span;
            double e=0.,s=0.;
            for(int j=start;j<end;j++){
                double a=input[off+j];
                e+=a*a;
                s+=a*refs[j];
            }
            output[pos]=s/sqrt(e*power>floor?e*power:floor);
        }
    }
}

