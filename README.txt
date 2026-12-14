<p align="center">
  <img src="figs/Schéma_DMD.png" alt="Streaming-parallel-DMD" width="400"/>
  <br/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg"/></a>
  <a href="#"><img src="https://img.shields.io/badge/build-passing-brightgreen"/></a>
  <a href="#"><img src="https://img.shields.io/badge/code%20quality-lightgrey"/></a>


</p>









## Table of contents


  * [Description](#description)
  * [Installation](#Installation)
  * [Preprocessing](#Preprocessing)
  * [Testing](#Testing)
  * [References](#references)
  * [License](#license)




# Description
Our library provides a comprehensive set of methods for computing the Singular Value Decomposition (SVD), available in both sequential and parallel versions. Designed in a modular and well-structured manner, it ensures simple, flexible, and easily portable usage across various computing environments, including distributed architectures and GPU-accelerated systems. The library allows:

1. **Streaming SVD**: Our library provides the first implementation of the Levy and Lindenbaum([(Levy and Lindenbaum 1998)](#Levy-and-Lindenbaum-1998) approach on multiple  GPUs. We use mpi4py to enable inter-process communication in an HPC environment, and CuPy to perform algebraic operations (QR decomposition, SVD, matrix products, etc.) on GPUs;

2. **Direct Parallel SVD**: Our library provides a variety of direct methods for computing the SVD in parallel, including the approximate snapshot method [(Wang et al 2016)](#Wang-et-al-2016), snapshot method, and SVD via the TSQR method [(Wang et al 2016)](#Wang-et-al-2016). These methods use mpi4py to enable communication between processes running on different cores.


3. **Serial SVD**: The library provides a serial implementation of the Levy and Lindenbaum method.

# Installation
Use the following commands to install the library locally<br>

1. Clone the repo
```bash
$ git clone https://github.com/YassinAJANIF/HLL-SVD.git
$ cd  HLL-SVD
```

2. Create & activate a Conda environment (recommended)

