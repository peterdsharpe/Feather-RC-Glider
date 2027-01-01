//! Small dense matrices, for the masses that every way of moving shares.

pub type Vector<const N: usize> = [f64; N];
pub type Matrix<const N: usize> = [[f64; N]; N];

pub fn times<const N: usize>(a: &Matrix<N>, x: &Vector<N>) -> Vector<N> {
    std::array::from_fn(|i| a[i].iter().zip(x).map(|(a, x)| a * x).sum())
}

/// The inverse, by Gauss and Jordan with the largest pivot of each column.
pub fn inverse<const N: usize>(a: &Matrix<N>) -> Matrix<N> {
    let mut a = *a;
    let mut b = [[0.0; N]; N];
    for (i, row) in b.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for k in 0..N {
        let p = (k..N).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap_or(k);
        a.swap(k, p);
        b.swap(k, p);
        let d = 1.0 / a[k][k];
        for j in 0..N {
            a[k][j] *= d;
            b[k][j] *= d;
        }
        for i in (0..N).filter(|&i| i != k) {
            let f = a[i][k];
            if f != 0.0 {
                for j in 0..N {
                    a[i][j] -= f * a[k][j];
                    b[i][j] -= f * b[k][j];
                }
            }
        }
    }
    b
}
