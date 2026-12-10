// `Tensor` doesn't implement `Debug`
// the trait `Debug` is not implemented for `Tensor`
// add `#[derive(Debug)]` to `Tensor` or manually `impl Debug for Tensor`

#[derive(Debug)]

pub struct Tensor {
    pub data: Vec<f32>, // need pub in field if wanna access the field outside of the file
    pub rows: usize,
    pub cols: usize,
}

impl Tensor {
    pub fn new(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self { data, rows, cols }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0; rows * cols],
            rows,
            cols,
        }
    }

    pub fn display(&self) {
        println!("Tensor ({}x{}):", self.rows, self.cols);
        for row in 0..self.rows {
            let start = row * self.cols;
            let end = start + self.cols;
            println!("  {:?}", &self.data[start..end]);
        }
    }

    pub fn get(&self, r: usize, c: usize) -> f32 {
        return self.data[r * self.cols + c];
    }

    pub fn set(&mut self, r: usize, c: usize, val: f32) {
        self.data[r * self.cols + c] = val;
    }

    pub fn embed(&self, ids: &[usize]) -> Tensor {
        let mut out: Tensor = Tensor::zeros(ids.len(), self.cols);

        for (row, id) in ids.iter().enumerate() {
            for col in 0..self.cols {
                out.set(row, col, self.get(*id, col));
            }
        }
        return out;
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);

        let mut data: Vec<f32> = vec![0.0; self.rows * self.cols];

        for i in 0..self.data.len() {
            data[i] = self.data[i] + other.data[i];
        }

        let out: Tensor = Tensor::new(data, self.rows, self.cols);
        return out;
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.cols, other.rows);

        let mut c: Tensor = Tensor::zeros(self.rows, other.cols);
        let mut total: f32;
        for i in 0..self.rows {
            for j in 0..other.cols {
                total = 0.0;

                for k in 0..self.cols {
                    total = total + (self.get(i, k) * other.get(k, j));
                }

                c.set(i, j, total);
            }
        }

        assert_eq!(c.data.len(), self.rows * other.cols);

        return c;
    }

    pub fn transpose(&self) -> Tensor {
        let mut data: Vec<f32> = vec![0.0; self.data.len()];
        for row in 0..self.rows {
            for col in 0..self.cols {
                data[col * self.rows + row] = self.get(row, col);
            }
        }

        return Tensor::new(data, self.cols, self.rows);
    }

    pub fn scale(&self, factor: f32) -> Tensor {
        let data: Vec<f32> = self.data.iter().map(|&x| x * factor).collect();
        // let mut data: Vec<f32> = self.data.clone();

        // for i in 0..self.data.len() {
        //     data[i] = data[i] * factor;
        // }

        return Tensor::new(data, self.rows, self.cols);
    }

    pub fn causal_mask(&self) -> Tensor {
        // No peeking wall
        let mut data = self.data.clone();

        for row in 0..self.rows {
            for col in 0..self.cols {
                if col > row {
                    data[row * self.cols + col] = f32::NEG_INFINITY;
                }
            }
        }
        return Tensor::new(data, self.rows, self.cols);
    }

    pub fn softmax(&self) -> Tensor {
        let mut data: Vec<f32> = vec![f32::NEG_INFINITY; self.data.len()];
        let mut max_val: f32;
        for row in 0..self.rows {
            max_val = f32::NEG_INFINITY;

            for col in 0..self.cols {
                let idx = row * self.cols + col;
                if self.data[idx] > max_val {
                    max_val = self.data[idx];
                }
            }

            let mut row_exps: Vec<f32> = Vec::new();

            let mut sum: f32 = 0.0;
            for col in 0..self.cols {
                // Why? Subtracting max_val before .exp() keeps all exponents ≤0,
                // so e^x is always between 0.0 and 1.0 and never overflows to NaN!
                let e = (self.get(row, col) - max_val).exp();
                sum += e;
                row_exps.push(e);
            }

            for col in 0..self.cols {
                data[row * self.cols + col] = row_exps[col] / sum;
            }
        }

        return Tensor::new(data, self.rows, self.cols);
    }

    pub fn relu(&self) -> Tensor {
        let data: Vec<f32> = self.data.iter().map(|&x| x.max(0.0)).collect();
        Tensor::new(data, self.rows, self.cols)
    }
}
