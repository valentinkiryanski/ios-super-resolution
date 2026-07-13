#include "fft.h"

#include <cmath>
#include <mutex>
#include <limits>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif


namespace hhsr {


namespace {

constexpr double kPi = 3.14159265358979323846;


inline bool is_pow2(int n)
{
    return n > 0 && (n & (n - 1)) == 0;
}


inline int next_pow2(int n)
{
    int m = 1;
    while (m < n)
        m <<= 1;
    return m;
}


// -------------------------------------------------------------------------
// Power of two FFT
// -------------------------------------------------------------------------

#ifdef __APPLE__


FFTSetup g_setup = nullptr;
vDSP_Length g_log2max = 0;


void ensure_setup(vDSP_Length log2n)
{
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);

    if (!g_setup || log2n > g_log2max)
    {
        if (g_setup)
            vDSP_destroy_fftsetup(g_setup);

        g_setup = vDSP_create_fftsetup(
            log2n,
            kFFTRadix2
        );

        g_log2max = log2n;
    }
}


void fft_pow2_raw(
        std::vector<cf>& a,
        int sign)
{
    int n = (int)a.size();

    if (n <= 1)
        return;


    vDSP_Length log2n = 0;

    while ((1 << log2n) < n)
        log2n++;


    ensure_setup(log2n);


    std::vector<float> re(n);
    std::vector<float> im(n);


    for (int i = 0; i < n; i++)
    {
        re[i] = a[i].real();
        im[i] = a[i].imag();
    }


    DSPSplitComplex sc;

    sc.realp = re.data();
    sc.imagp = im.data();


    vDSP_fft_zip(
        g_setup,
        &sc,
        1,
        log2n,
        sign < 0 ?
            kFFTDirection_Forward :
            kFFTDirection_Inverse
    );


    for (int i = 0; i < n; i++)
        a[i] = cf(re[i], im[i]);
}


#else


void fft_pow2_raw(
        std::vector<cf>& a,
        int sign)
{
    int n = (int)a.size();


    for (int i=1,j=0;i<n;i++)
    {
        int bit=n>>1;

        for(;j&bit;bit>>=1)
            j^=bit;

        j^=bit;


        if(i<j)
            std::swap(a[i],a[j]);
    }


    for(int len=2;len<=n;len<<=1)
    {
        double ang =
            sign * 2.0*kPi/len;


        cf wlen(
            cos(ang),
            sin(ang)
        );


        for(int i=0;i<n;i+=len)
        {
            cf w(1.f,0.f);


            for(int k=0;k<len/2;k++)
            {
                cf u=a[i+k];
                cf v=a[i+k+len/2]*w;


                a[i+k]=u+v;
                a[i+k+len/2]=u-v;


                w*=wlen;
            }
        }
    }
}


#endif



// -------------------------------------------------------------------------
// Bluestein arbitrary FFT
// -------------------------------------------------------------------------

void fft_bluestein(
        std::vector<cf>& a,
        int sign)
{
    int n=(int)a.size();

    int m=next_pow2(
        2*n-1
    );


    std::vector<cf>w(n);


    for(int k=0;k<n;k++)
    {
        long long kk =
            ((long long)k*k)%(2LL*n);


        double ang =
            sign*kPi*(double)kk/(double)n;


        w[k]=cf(
            cos(ang),
            sin(ang)
        );
    }


    std::vector<cf>A(
        m,
        cf(0,0)
    );

    std::vector<cf>B(
        m,
        cf(0,0)
    );


    for(int k=0;k<n;k++)
        A[k]=a[k]*w[k];


    B[0]=std::conj(w[0]);


    for(int k=1;k<n;k++)
    {
        cf v=std::conj(w[k]);

        B[k]=v;
        B[m-k]=v;
    }


    fft_pow2_raw(A,-1);
    fft_pow2_raw(B,-1);


    for(int i=0;i<m;i++)
        A[i]*=B[i];


    fft_pow2_raw(A,+1);


    float inv =
        1.f/(float)m;


    for(int k=0;k<n;k++)
        a[k]=A[k]*inv*w[k];
}



void roll2d(
        std::vector<cf>& d,
        int H,
        int W,
        int sy,
        int sx)
{
    sy=((sy%H)+H)%H;
    sx=((sx%W)+W)%W;


    if(sy==0 && sx==0)
        return;


    std::vector<cf> tmp(
        (size_t)H*W
    );


    for(int y=0;y<H;y++)
    {
        for(int x=0;x<W;x++)
        {
            int ny=(y+sy)%H;
            int nx=(x+sx)%W;

            tmp[(size_t)ny*W+nx]
                =
            d[(size_t)y*W+x];
        }
    }

    d.swap(tmp);
}



}


// -------------------------------------------------------------------------
// Public FFT
// -------------------------------------------------------------------------


void fft_1d(
        std::vector<cf>& a,
        bool inverse)
{
    int n=(int)a.size();

    int sign=inverse ? 1 : -1;


    if(is_pow2(n))
        fft_pow2_raw(a,sign);
    else
        fft_bluestein(a,sign);


    if(inverse)
    {
        float s=1.f/n;

        for(auto& x:a)
            x*=s;
    }
}



void fft_2d(
        std::vector<cf>& data,
        int h,
        int w,
        bool inverse)
{
    std::vector<cf> line;


    line.resize(w);


    for(int y=0;y<h;y++)
    {
        for(int x=0;x<w;x++)
            line[x]=data[(size_t)y*w+x];


        fft_1d(line,inverse);


        for(int x=0;x<w;x++)
            data[(size_t)y*w+x]=line[x];
    }



    line.resize(h);


    for(int x=0;x<w;x++)
    {
        for(int y=0;y<h;y++)
            line[y]=data[(size_t)y*w+x];


        fft_1d(line,inverse);


        for(int y=0;y<h;y++)
            data[(size_t)y*w+x]=line[y];
    }
}




// -------------------------------------------------------------------------
// FFT grey
// -------------------------------------------------------------------------


Image fft_grey_lowpass(
        const Image& raw)
{
    int H=raw.h;
    int W=raw.w;


    Image out(H,W,1);


    std::vector<cf>d(
        (size_t)H*W
    );


    for(int i=0;i<H*W;i++)
        d[i]=cf(raw.data[i],0);



    fft_2d(
        d,
        H,
        W,
        false
    );


    roll2d(
        d,
        H,
        W,
        H/2,
        W/2
    );


    int hy=H/4;
    int wx=W/4;


    for(int y=0;y<H;y++)
    {
        for(int x=0;x<W;x++)
        {
            if(
                y<hy ||
                y>=H-hy ||
                x<wx ||
                x>=W-wx
            )
            {
                d[(size_t)y*W+x]
                    =
                cf(0,0);
            }
        }
    }


    roll2d(
        d,
        H,
        W,
        H-H/2,
        W-W/2
    );


    fft_2d(
        d,
        H,
        W,
        true
    );


    for(int i=0;i<H*W;i++)
        out.data[i]=d[i].real();


    return out;
}



// -------------------------------------------------------------------------
// FFT block matching
// -------------------------------------------------------------------------


std::vector<f32> fft_cross_correlation(
        const std::vector<f32>& a,
        const std::vector<f32>& b,
        int h,
        int w)
{
    std::vector<cf>A(
        (size_t)h*w
    );

    std::vector<cf>B(
        (size_t)h*w
    );


    for(int i=0;i<h*w;i++)
    {
        A[i]=cf(a[i],0);
        B[i]=cf(b[i],0);
    }


    fft_2d(
        A,
        h,
        w,
        false
    );


    fft_2d(
        B,
        h,
        w,
        false
    );


    for(int i=0;i<h*w;i++)
        A[i]*=std::conj(B[i]);


    fft_2d(
        A,
        h,
        w,
        true
    );


    std::vector<f32> out(
        (size_t)h*w
    );


    for(int i=0;i<h*w;i++)
        out[i]=A[i].real();


    return out;
}




void fft_find_best_shift(
        const Image& ref_tile,
        const Image& moving,
        int ox,
        int oy,
        int tile_size,
        int search_radius,
        int& best_dx,
        int& best_dy)
{

    int size =
        tile_size +
        2*search_radius;



    std::vector<f32>A(
        (size_t)size*size
    );

    std::vector<f32>B(
        (size_t)size*size
    );



    for(int y=0;y<size;y++)
    {
        for(int x=0;x<size;x++)
        {
            int iy=oy+y-search_radius;
            int ix=ox+x-search_radius;


            if(iy>=0 &&
               iy<ref_tile.h &&
               ix>=0 &&
               ix<ref_tile.w)
            {
                A[y*size+x]=
                    ref_tile.at(iy,ix);
            }


            int my=oy+y-search_radius;
            int mx=ox+x-search_radius;


            if(my>=0 &&
               my<moving.h &&
               mx>=0 &&
               mx<moving.w)
            {
                B[y*size+x]=
                    moving.at(my,mx);
            }
        }
    }



    auto corr =
        fft_cross_correlation(
            A,
            B,
            size,
            size
        );



    float best =
        -std::numeric_limits<float>::infinity();


    best_dx=0;
    best_dy=0;


    for(int dy=-search_radius;
        dy<=search_radius;
        dy++)
    {
        for(int dx=-search_radius;
            dx<=search_radius;
            dx++)
        {
            int yy=(dy+size)%size;
            int xx=(dx+size)%size;


            float c=
                corr[yy*size+xx];


            if(c>best)
            {
                best=c;

                best_dx=dx;
                best_dy=dy;
            }
        }
    }
}



} // namespace hhsr