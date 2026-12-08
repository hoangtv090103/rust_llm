// `Tensor` doesn't implement `Debug`
// the trait `Debug` is not implemented for `Tensor`
// add `#[derive(Debug)]` to `Tensor` or manually `impl Debug for Tensor`

#[derive(Debug)]

pub struct Tensor {
    pub data: Vec<f32>, // need pub in field if wanna access the field outside of the file
    rows: usize,
    cols: usize,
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
        
        let mut data:Vec<f32> = vec![0.0; self.rows*self.cols];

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
}
