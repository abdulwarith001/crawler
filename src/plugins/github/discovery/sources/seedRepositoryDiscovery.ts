import type { RepositoryCandidate } from '../types/index.js';

export class SeedRepositoryDiscovery {
  private static readonly SEED_REPOSITORIES: Array<{
    repo: string;
    language: string;
    stars: number;
    license: string;
    description: string;
  }> = [
    // TypeScript & JavaScript Ecosystem
    { repo: 'facebook/react', language: 'JavaScript', stars: 228000, license: 'MIT', description: 'The library for web and native user interfaces.' },
    { repo: 'vercel/next.js', language: 'TypeScript', stars: 125000, license: 'MIT', description: 'The React Framework for the Web.' },
    { repo: 'nodejs/node', language: 'JavaScript', stars: 106000, license: 'MIT', description: 'Node.js JavaScript runtime.' },
    { repo: 'microsoft/TypeScript', language: 'TypeScript', stars: 99000, license: 'Apache-2.0', description: 'TypeScript is a superset of JavaScript that compiles to clean JavaScript output.' },
    { repo: 'vuejs/core', language: 'TypeScript', stars: 45000, license: 'MIT', description: 'Vue.js is a progressive, incrementally-adoptable JavaScript framework.' },
    { repo: 'nestjs/nest', language: 'TypeScript', stars: 66000, license: 'MIT', description: 'A progressive Node.js framework for building efficient, scalable applications.' },
    { repo: 'expressjs/express', language: 'JavaScript', stars: 64000, license: 'MIT', description: 'Fast, unopinionated, minimalist web framework for Node.js.' },
    { repo: 'vitejs/vite', language: 'TypeScript', stars: 69000, license: 'MIT', description: 'Next generation frontend tooling.' },
    { repo: 'colinhacks/zod', language: 'TypeScript', stars: 33000, license: 'MIT', description: 'TypeScript-first schema validation with static type inference.' },
    { repo: 'trpc/trpc', language: 'TypeScript', stars: 35000, license: 'MIT', description: 'Move Fast and Break Nothing. End-to-end typesafe APIs made easy.' },
    { repo: 'prisma/prisma', language: 'TypeScript', stars: 39000, license: 'Apache-2.0', description: 'Next-generation ORM for Node.js & TypeScript.' },
    { repo: 'drizzle-team/drizzle-orm', language: 'TypeScript', stars: 37000, license: 'Apache-2.0', description: 'Headless TypeScript ORM with a focus on type safety.' },

    // Python Ecosystem
    { repo: 'django/django', language: 'Python', stars: 79000, license: 'BSD-3-Clause', description: 'The Web framework for perfectionists with deadlines.' },
    { repo: 'pallets/flask', language: 'Python', stars: 68000, license: 'BSD-3-Clause', description: 'The Python micro framework for building web applications.' },
    { repo: 'fastapi/fastapi', language: 'Python', stars: 76000, license: 'MIT', description: 'FastAPI framework, high performance, easy to learn, fast to code, ready for production.' },
    { repo: 'pytorch/pytorch', language: 'Python', stars: 84000, license: 'BSD-3-Clause', description: 'Tensors and Dynamic neural networks in Python with strong GPU acceleration.' },
    { repo: 'numpy/numpy', language: 'Python', stars: 27000, license: 'BSD-3-Clause', description: 'Fundamental package for scientific computing with Python.' },
    { repo: 'pandas-dev/pandas', language: 'Python', stars: 43000, license: 'BSD-3-Clause', description: 'Flexible and powerful data analysis / manipulation library for Python.' },
    { repo: 'scikit-learn/scikit-learn', language: 'Python', stars: 59000, license: 'BSD-3-Clause', description: 'scikit-learn: machine learning in Python.' },
    { repo: 'huggingface/transformers', language: 'Python', stars: 132000, license: 'Apache-2.0', description: 'State-of-the-art Machine Learning for Pytorch, TensorFlow, and JAX.' },
    { repo: 'sqlalchemy/sqlalchemy', language: 'Python', stars: 10000, license: 'MIT', description: 'The Database Toolkit for Python.' },

    // Rust Ecosystem
    { repo: 'rust-lang/rust', language: 'Rust', stars: 97000, license: 'MIT', description: 'Empowering everyone to build reliable and efficient software.' },
    { repo: 'tokio-rs/tokio', language: 'Rust', stars: 26000, license: 'MIT', description: 'A runtime for writing reliable, asynchronous, and slim applications with the Rust programming language.' },
    { repo: 'tokio-rs/axum', language: 'Rust', stars: 19000, license: 'MIT', description: 'Ergonomic and modular web framework built with Tokio, Tower, and Hyper.' },
    { repo: 'serde-rs/serde', language: 'Rust', stars: 9500, license: 'MIT', description: 'Serialization framework for Rust.' },
    { repo: 'bevyengine/bevy', language: 'Rust', stars: 36000, license: 'MIT', description: 'A refreshingly simple data-driven game engine built in Rust.' },
    { repo: 'BurntSushi/ripgrep', language: 'Rust', stars: 46000, license: 'MIT', description: 'ripgrep combines the usability of The Silver Searcher with the raw speed of grep.' },
    { repo: 'pola-rs/polars', language: 'Rust', stars: 31000, license: 'MIT', description: 'Fast multi-threaded, hybrid-out-of-core DataFrame library in Rust.' },

    // Go Ecosystem
    { repo: 'golang/go', language: 'Go', stars: 124000, license: 'BSD-3-Clause', description: 'The Go programming language.' },
    { repo: 'kubernetes/kubernetes', language: 'Go', stars: 110000, license: 'Apache-2.0', description: 'Production-Grade Container Scheduling and Management.' },
    { repo: 'moby/moby', language: 'Go', stars: 68000, license: 'Apache-2.0', description: 'The Moby Project - a collaborative project for the container ecosystem to assemble container-based systems.' },
    { repo: 'hashicorp/terraform', language: 'Go', stars: 42000, license: 'MPL-2.0', description: 'Terraform enables you to safely and predictably create, change, and improve infrastructure.' },
    { repo: 'prometheus/prometheus', language: 'Go', stars: 55000, license: 'Apache-2.0', description: 'The Prometheus monitoring system and time series database.' },
    { repo: 'gin-gonic/gin', language: 'Go', stars: 78000, license: 'MIT', description: 'Gin is a HTTP web framework written in Go.' },

    // C & C++ Ecosystem
    { repo: 'llvm/llvm-project', language: 'C++', stars: 30000, license: 'Apache-2.0', description: 'The LLVM Project is a collection of modular and reusable compiler and toolchain technologies.' },
    { repo: 'opencv/opencv', language: 'C++', stars: 78000, license: 'Apache-2.0', description: 'Open Source Computer Vision Library.' },
    { repo: 'protocolbuffers/protobuf', language: 'C++', stars: 65000, license: 'BSD-3-Clause', description: 'Protocol Buffers - Google data interchange format.' },
    { repo: 'grpc/grpc', language: 'C++', stars: 41000, license: 'Apache-2.0', description: 'The C based gRPC (C++, Python, Ruby, PHP, C#).' },
    { repo: 'redis/redis', language: 'C', stars: 66000, license: 'BSD-3-Clause', description: 'Redis is an in-memory database that persists on disk.' },
    { repo: 'curl/curl', language: 'C', stars: 35000, license: 'curl', description: 'A command line tool and library for transferring data with URL syntax.' },

    // Java & Kotlin Ecosystem
    { repo: 'spring-projects/spring-boot', language: 'Java', stars: 74000, license: 'Apache-2.0', description: 'Spring Boot helps you to create stand-alone, production-grade Spring-based Applications.' },
    { repo: 'JetBrains/kotlin', language: 'Kotlin', stars: 49000, license: 'Apache-2.0', description: 'The Kotlin Programming Language.' },
    { repo: 'square/okhttp', language: 'Kotlin', stars: 46000, license: 'Apache-2.0', description: 'Square’s meticulous HTTP client for the JVM, Android, and GraalVM.' },
    { repo: 'square/retrofit', language: 'Java', stars: 43000, license: 'Apache-2.0', description: 'A type-safe HTTP client for Android and the JVM.' },

    // C# Ecosystem
    { repo: 'dotnet/runtime', language: 'CSharp', stars: 15000, license: 'MIT', description: '.NET runtime and shared libraries.' },
    { repo: 'dotnet/aspnetcore', language: 'CSharp', stars: 35000, license: 'MIT', description: 'ASP.NET Core is a cross-platform .NET framework for building modern cloud apps.' },
    { repo: 'dotnet/roslyn', language: 'CSharp', stars: 18000, license: 'MIT', description: 'The .NET Compiler Platform ("Roslyn") provides open-source C# and Visual Basic compilers.' },
  ];

  public static getSeeds(): RepositoryCandidate[] {
    return this.SEED_REPOSITORIES.map((s) => {
      const [owner, name] = s.repo.split('/');
      return {
        repository: s.repo,
        owner,
        name,
        description: s.description,
        language: s.language,
        stars: s.stars,
        forks: Math.round(s.stars * 0.3),
        isFork: false,
        isArchived: false,
        license: s.license,
        topics: [s.language.toLowerCase(), 'framework', 'library'],
        updatedAt: new Date().toISOString(),
        createdAt: '2020-01-01T00:00:00Z',
        sizeKb: 50000,
        score: 0.95,
        estimatedCodeTokens: 500000,
      };
    });
  }
}
