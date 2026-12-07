mod tensor;
mod tokenizer;

use tensor::Tensor;
use tokenizer::Tokenizer;

fn main() {
    let tokenizer: Tokenizer = Tokenizer::new("hello world");

    let encoded: Vec<usize> = tokenizer.encode("hello");

    println!("Token IDs: {:?}", encoded);

    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2);
    let c = a.matmul(&b);
    println!("Matmul result: {:?}",c);
}
