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
// rfft2 / irfft2 (torch.fft.rfft2 / irfft2, backward norm)
// -------------------------------------------------------------------------

static void rfft1d_forward(const f32* in, int n, std::vector<cf>& out) {
    int kmax = n / 2;
    out.resize((size_t)kmax + 1);
    for (int k = 0; k <= kmax; ++k) {
        cf s(0.f, 0.f);
        for (int j = 0; j < n; ++j) {
            double ang = -2.0 * kPi * (double)k * (double)j / (double)n;
            s += cf(in[j], 0.f) * cf((f32)std::cos(ang), (f32)std::sin(ang));
        }
        out[(size_t)k] = s;
    }
}

static void irfft1d_inverse(const std::vector<cf>& in, int n, std::vector<f32>& out) {
    int nh = n / 2;
    out.resize((size_t)n);
    f32 inv = 1.f / (f32)n;
    for (int j = 0; j < n; ++j) {
        f32 s = in[0].real();
        for (int k = 1; k < nh; ++k) {
            double ang = 2.0 * kPi * (double)k * (double)j / (double)n;
            s += 2.f * (in[(size_t)k].real() * (f32)std::cos(ang) -
                        in[(size_t)k].imag() * (f32)std::sin(ang));
        }
        if (n % 2 == 0)
            s += in[(size_t)nh].real() * (f32)std::cos(kPi * (double)j);
        out[(size_t)j] = s * inv;
    }
}

std::vector<cf> rfft2_real_patch(const std::vector<f32>& real, int h, int w) {
    int cw = w / 2 + 1;
    std::vector<cf> freq((size_t)h * cw);
    std::vector<f32> row((size_t)w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[(size_t)x] = real[(size_t)y * w + x];
        std::vector<cf> rf;
        rfft1d_forward(row.data(), w, rf);
        for (int k = 0; k < cw; ++k) freq[(size_t)y * cw + k] = rf[(size_t)k];
    }
    for (int k = 0; k < cw; ++k) {
        std::vector<cf> col((size_t)h);
        for (int y = 0; y < h; ++y) col[(size_t)y] = freq[(size_t)y * cw + k];
        fft_1d(col, false);
        for (int y = 0; y < h; ++y) freq[(size_t)y * cw + k] = col[(size_t)y];
    }
    return freq;
}

std::vector<f32> irfft2_real_patch(const std::vector<cf>& freq, int freq_h, int freq_w,
                                   int out_h, int out_w) {
    int cw = freq_w;
    std::vector<cf> buf = freq;
    for (int k = 0; k < cw; ++k) {
        std::vector<cf> col((size_t)freq_h);
        for (int y = 0; y < freq_h; ++y) col[(size_t)y] = buf[(size_t)y * cw + k];
        fft_1d(col, true);
        for (int y = 0; y < freq_h; ++y) buf[(size_t)y * cw + k] = col[(size_t)y];
    }
    std::vector<f32> out((size_t)out_h * out_w);
    for (int y = 0; y < out_h; ++y) {
        std::vector<cf> row((size_t)cw);
        for (int k = 0; k < cw; ++k) row[(size_t)k] = buf[(size_t)y * cw + k];
        std::vector<f32> row_real;
        irfft1d_inverse(row, out_w, row_real);
        for (int x = 0; x < out_w; ++x) out[(size_t)y * out_w + x] = row_real[(size_t)x];
    }
    return out;
}

static void fftshift2d(std::vector<f32>& d, int h, int w) {
    int h2 = h / 2, w2 = w / 2;
    std::vector<f32> tmp((size_t)h * w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            tmp[(size_t)((y + h2) % h) * w + (x + w2) % w] = d[(size_t)y * w + x];
    d.swap(tmp);
}

static f32 box_sum_sq(const f32* patch, int P, int tile_size, int oy, int ox) {
    f32 s = 0.f;
    for (int i = 0; i < tile_size; ++i)
        for (int j = 0; j < tile_size; ++j) {
            f32 v = patch[(size_t)(oy + i) * P + (ox + j)];
            s += v * v;
        }
    return s;
}

// block_matching.py align_lvl_block_matching_L2 (single tile).
void block_match_l2_tile(const Image& ref, const Image& moving, int ty, int tx,
                         int tile_size, int search_radius,
                         f32 align_dx, f32 align_dy,
                         int& out_dx, int& out_dy) {
    out_dx = 0;
    out_dy = 0;
    if (ref.h <= 0 || ref.w <= 0 || moving.h <= 0 || moving.w <= 0) return;

    int P = tile_size + 2 * search_radius;
    int corr_size = 2 * search_radius + 1;
    int igx = (int)std::lround(align_dx);
    int igy = (int)std::lround(align_dy);
    int top = ty * tile_size + igy;
    int left = tx * tile_size + igx;
    const int mh = moving.h - 1;
    const int mw = moving.w - 1;

    thread_local std::vector<f32> ref_tile;
    thread_local std::vector<f32> search;
    thread_local std::vector<cf> ref_rfft;
    thread_local std::vector<cf> mov_rfft;
    thread_local std::vector<cf> prod;
    thread_local std::vector<f32> corrs;

    ref_tile.assign((size_t)P * P, 0.f);
    int oy = ty * tile_size, ox = tx * tile_size;
    for (int i = 0; i < tile_size; ++i)
        for (int j = 0; j < tile_size; ++j)
            if (ref.inside(oy + i, ox + j))
                ref_tile[(size_t)i * P + j] = ref.at(oy + i, ox + j);
    ref_rfft = rfft2_real_patch(ref_tile, P, P);

    search.assign((size_t)P * P, 0.f);
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < P; ++j) {
            int yy = top + i - search_radius;
            int xx = left + j - search_radius;
            yy = std::clamp(yy, 0, mh);
            xx = std::clamp(xx, 0, mw);
            search[(size_t)i * P + j] = moving.at(yy, xx);
        }
    }

    mov_rfft = rfft2_real_patch(search, P, P);
    int cw = P / 2 + 1;
    prod.resize((size_t)P * cw);
    for (size_t i = 0; i < prod.size(); ++i)
        prod[i] = std::conj(ref_rfft[i]) * mov_rfft[i];

    corrs = irfft2_real_patch(prod, P, cw, P, P);
    fftshift2d(corrs, P, P);

    int crop = (P - 1 - corr_size) / 2;
    int c0 = crop + 1;
    int c1 = crop + corr_size + 1;

    f32 best = std::numeric_limits<f32>::infinity();
    for (int py = 0; py < corr_size; ++py) {
        for (int px = 0; px < corr_size; ++px) {
            int cy = c0 + py, cx = c0 + px;
            f32 l2s = box_sum_sq(search.data(), P, tile_size, py, px);
            f32 c = corrs[(size_t)cy * P + cx];
            f32 err = l2s - 2.f * c;
            if (err < best) {
                best = err;
                out_dx = px - corr_size / 2;
                out_dy = py - corr_size / 2;
            }
        }
    }
}

} // namespace hhsr