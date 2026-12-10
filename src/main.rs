mod tensor;
mod tokenizer;

use tensor::Tensor;
use tokenizer::Tokenizer;

fn main() {
    let tok = Tokenizer::new("abih"); // sorted vocab: 0='a', 1='b', 2='h', 3='i'
    let ids = tok.encode("hi");

    println!("Encoded: {:?} -> Decoded: {}", ids, tok.decode(&ids));

    // let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    // let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2);
    // let c = a.matmul(&b);
    // println!("Matmul result: {:?}",c);

    let w_emb = Tensor::new(
        vec![
            0.1, 0.2, // 0: 'a'
            0.3, 0.4, // 1: 'b'
            0.7, 0.8, // 2: 'h'
            0.5, 0.6, // 3: 'i'
        ],
        4,
        2,
    );
    let w_pos = Tensor::new(
        vec![
            0.01, 0.02, // pos 0
            0.03, 0.04, // pos 1
            0.05, 0.06, // pos 2
            0.07, 0.08, // pos 3
        ],
        4,
        2,
    );

    let tok_emb = w_emb.embed(&ids);
    let pos_ids: Vec<usize> = (0..ids.len()).collect();
    let pos_emb = w_pos.embed(&pos_ids);

    let x = tok_emb.add(&pos_emb);

    println!("Input X: {:?}", x.display());
    println!("Transpose X: {:?}", x.transpose().display());

    let w_q = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    let w_k = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    let w_v = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], 2, 2);

    let q = x.matmul(&w_q);
    let k = x.matmul(&w_k);
    let v = x.matmul(&w_v);

    let scale = 1.0 / (x.cols as f32).sqrt();
    let probs = q
        .matmul(&k.transpose())
        .scale(scale)
        .causal_mask()
        .softmax();
    let attn_out = probs.matmul(&v);

    println!("Attention Probs:");
    probs.display();
    println!("Attention Output:");
    attn_out.display();

    let x1 = x.add(&attn_out);

    let w1 = Tensor::new(
        vec![
            0.5, -0.2, 0.3, 0.1, -0.4, 0.6, 0.2, -0.1, -0.3, 0.4, 0.2, -0.5, 0.7, -0.1, 0.4, 0.3,
        ],
        2,
        8,
    );
    let w2 = Tensor::new(
        vec![
            0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3, 0.4, 0.2, -0.1, 0.3, 0.5, -0.2, 0.2, 0.1,
        ],
        8,
        2,
    );

    let mlp_out = x1.matmul(&w1).relu().matmul(&w2);
    let x2 = x1.add(&mlp_out);

    let w_head = Tensor::new(
        vec![
            0.1, 0.2, -0.3, 0.8, // trait 0 votes for ['a', 'b', 'h', 'i']
            0.4, -0.1, 0.2, 0.5, // trait 1 votes for ['a', 'b', 'h', 'i']
        ],
        2,
        4,
    );

    let logits = x2.matmul(&w_head);
    let next_token_probs = logits.softmax();

    println!("Next-Token Probabilities (Row 0 = after 'h', Row 1 = after 'hi'):");
    next_token_probs.display();
}
