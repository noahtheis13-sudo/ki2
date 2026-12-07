use std::f64::consts::PI;

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() as f64 / u64::MAX as f64)
    }
    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let u1 = (self.next_u64() as f64 + 1.0) / (u64::MAX as f64 + 2.0);
        let u2 = self.next_u64() as f64 / u64::MAX as f64;
        mu + sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

pub const CORPUS: &str = include_str!("corpus.py");

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct CharLM {
    pub vocab: Vec<char>,
    pub stoi: std::collections::HashMap<char, usize>,
    pub itos: Vec<char>,
    pub ctx: usize,
    pub emb: usize,
    pub hidden: usize,
    e: Vec<Vec<f64>>,
    w1: Vec<Vec<f64>>,
    b1: Vec<f64>,
    w2: Vec<Vec<f64>>,
    b2: Vec<f64>,
    de: Vec<Vec<f64>>,
    dw1: Vec<Vec<f64>>,
    db1: Vec<f64>,
    dw2: Vec<Vec<f64>>,
    db2: Vec<f64>,
    cache: Option<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>)>,
}

impl CharLM {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng(seed.max(1));
        let vocab: Vec<char> = CORPUS.chars().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let stoi: std::collections::HashMap<char, usize> = vocab.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let itos = vocab.clone();
        let (ctx, emb, hidden) = (8, 16, 96);
        let nv = vocab.len();
        let e = (0..nv).map(|_| (0..emb).map(|_| rng.gauss(0.0, 0.1)).collect()).collect();
        let s1 = (2.0 / (ctx * emb) as f64).sqrt();
        let w1 = (0..ctx * emb).map(|_| (0..hidden).map(|_| rng.gauss(0.0, s1)).collect()).collect();
        let b1 = vec![0.0; hidden];
        let s2 = (2.0 / hidden as f64).sqrt();
        let w2 = (0..hidden).map(|_| (0..nv).map(|_| rng.gauss(0.0, s2)).collect()).collect();
        let b2 = vec![0.0; nv];
        CharLM {
            vocab, stoi, itos, ctx, emb, hidden, e, w1, b1, w2, b2,
            de: vec![vec![0.0; emb]; nv],
            dw1: vec![vec![0.0; hidden]; ctx * emb],
            db1: vec![0.0; hidden],
            dw2: vec![vec![0.0; nv]; hidden],
            db2: vec![0.0; nv],
            cache: None,
        }
    }

    pub fn n_params(&self) -> usize {
        self.e.len() * self.emb + self.ctx * self.emb * self.hidden + self.hidden + self.hidden * self.vocab.len() + self.vocab.len()
    }

    fn forward(&mut self, window: &[usize]) -> Vec<f64> {
        let mut x = Vec::with_capacity(self.ctx * self.emb);
        for &idx in window {
            x.extend_from_slice(&self.e[idx]);
        }
        let mut h = Vec::with_capacity(self.hidden);
        for j in 0..self.hidden {
            let mut s = self.b1[j];
            for i in 0..x.len() {
                s += x[i] * self.w1[i][j];
            }
            h.push(s.max(0.0));
        }
        let mut logits = Vec::with_capacity(self.vocab.len());
        for j in 0..self.vocab.len() {
            let mut s = self.b2[j];
            for i in 0..self.hidden {
                s += h[i] * self.w2[i][j];
            }
            logits.push(s);
        }
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|e| e / s).collect();
        self.cache = Some((window.to_vec(), x, h, probs.clone()));
        probs
    }

    fn backward(&mut self, window: &[usize], target: usize) {
        let (_, x, h, probs) = self.cache.clone().unwrap();
        let mut grad_logits = probs.clone();
        grad_logits[target] -= 1.0;
        let nv = self.vocab.len();
        for j in 0..nv {
            self.db2[j] += grad_logits[j];
        }
        for i in 0..self.hidden {
            for j in 0..nv {
                self.dw2[i][j] += h[i] * grad_logits[j];
            }
        }
        let mut grad_h = vec![0.0; self.hidden];
        for i in 0..self.hidden {
            let mut s = 0.0;
            for j in 0..nv {
                s += grad_logits[j] * self.w2[i][j];
            }
            grad_h[i] = s;
        }
        let grad_hpre: Vec<f64> = (0..self.hidden).map(|i| if h[i] > 0.0 { grad_h[i] } else { 0.0 }).collect();
        let xin = x.len();
        for i in 0..xin {
            for j in 0..self.hidden {
                self.dw1[i][j] += x[i] * grad_hpre[j];
            }
        }
        for j in 0..self.hidden {
            self.db1[j] += grad_hpre[j];
        }
        let mut grad_x = vec![0.0; xin];
        for k in 0..xin {
            grad_x[k] = dot(&grad_hpre, &self.w1[k]);
        }
        for (pos, &idx) in window.iter().enumerate() {
            for e in 0..self.emb {
                self.de[idx][e] += grad_x[pos * self.emb + e];
            }
        }
    }

    fn zero_grads(&mut self) {
        for row in &mut self.de { for v in row.iter_mut() { *v = 0.0; } }
        for row in &mut self.dw1 { for v in row.iter_mut() { *v = 0.0; } }
        for v in &mut self.db1 { *v = 0.0; }
        for row in &mut self.dw2 { for v in row.iter_mut() { *v = 0.0; } }
        for v in &mut self.db2 { *v = 0.0; }
    }

    fn scale_grads(&mut self, s: f64) {
        for row in &mut self.de { for v in row.iter_mut() { *v *= s; } }
        for row in &mut self.dw1 { for v in row.iter_mut() { *v *= s; } }
        for v in &mut self.db1 { *v *= s; }
        for row in &mut self.dw2 { for v in row.iter_mut() { *v *= s; } }
        for v in &mut self.db2 { *v *= s; }
    }

    pub fn train(&mut self, epochs: usize, lr: f64, momentum: f64, batch: usize, verbose: bool) {
        let mut rng = Rng(99);
        let data: Vec<usize> = CORPUS.chars().filter_map(|c| self.stoi.get(&c).copied()).collect();
        let n = data.len() - self.ctx;
        let mut vw1 = vec![vec![0.0; self.hidden]; self.ctx * self.emb];
        let mut vb1 = vec![0.0; self.hidden];
        let mut vw2 = vec![vec![0.0; self.vocab.len()]; self.hidden];
        let mut vb2 = vec![0.0; self.vocab.len()];
        let mut ve = vec![vec![0.0; self.emb]; self.vocab.len()];
        for epoch in 0..epochs {
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            let mut total = 0.0;
            self.zero_grads();
            let mut count = 0;
            for &step in &order {
                let window = &data[step..step + self.ctx];
                let target = data[step + self.ctx];
                let probs = self.forward(window);
                total += -probs[target].max(1e-12).ln();
                self.backward(window, target);
                count += 1;
                if count == batch {
                    self.scale_grads(1.0 / count as f64);
                    sgd_step(&mut self.e, &self.de, &mut ve, lr, momentum);
                    sgd_step(&mut self.w1, &self.dw1, &mut vw1, lr, momentum);
                    sgd_step_vec(&mut self.b1, &self.db1, &mut vb1, lr, momentum);
                    sgd_step(&mut self.w2, &self.dw2, &mut vw2, lr, momentum);
                    sgd_step_vec(&mut self.b2, &self.db2, &mut vb2, lr, momentum);
                    self.zero_grads();
                    count = 0;
                }
            }
            if verbose {
                println!("Code-Epoche {:>3}/{}  Loss: {:.4}", epoch + 1, epochs, total / n as f64);
            }
        }
    }

    pub fn generate(&mut self, prompt: &str, length: usize, temperature: f64, seed: u64) -> String {
        let mut rng = Rng(seed.max(1));
        let mut window: Vec<usize> = prompt.chars().filter_map(|c| self.stoi.get(&c).copied()).collect();
        window = window.into_iter().rev().take(self.ctx).collect::<Vec<_>>().into_iter().rev().collect();
        let mut w = vec![0usize; self.ctx - window.len()];
        w.extend(window);
        let mut out: String = prompt.to_string();
        for _ in 0..length {
            let probs = self.forward(&w);
            let scaled: Vec<f64> = probs.iter().map(|p| p.max(1e-12).ln() / temperature).collect();
            let m = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scaled.iter().map(|v| (v - m).exp()).collect();
            let s: f64 = exps.iter().sum();
            let r = rng.uniform(0.0, s);
            let mut acc = 0.0;
            let mut nxt = 0;
            for (i, e) in exps.iter().enumerate() {
                acc += e;
                if r <= acc {
                    nxt = i;
                    break;
                }
            }
            out.push(self.itos[nxt]);
            w.remove(0);
            w.push(nxt);
        }
        out
    }
}

fn sgd_step(p: &mut [Vec<f64>], g: &[Vec<f64>], v: &mut [Vec<f64>], lr: f64, momentum: f64) {
    for i in 0..p.len() {
        for j in 0..p[i].len() {
            v[i][j] = momentum * v[i][j] - lr * g[i][j];
            p[i][j] += v[i][j];
        }
    }
}

fn sgd_step_vec(p: &mut [f64], g: &[f64], v: &mut [f64], lr: f64, momentum: f64) {
    for j in 0..p.len() {
        v[j] = momentum * v[j] - lr * g[j];
        p[j] += v[j];
    }
}

