/**
 * Universal Node.js Global Polyfills.
 * Ensures Node 18/20 compatibility for undici, fetch, pdf-parse, and DOM utilities.
 */

// 1. File Polyfill
if (typeof globalThis.File === 'undefined') {
  try {
    if (typeof globalThis.Blob !== 'undefined') {
      class FilePolyfill extends (globalThis.Blob as any) {
        name: string;
        lastModified: number;
        constructor(chunks: any[] = [], name = 'file', options: any = {}) {
          super(chunks, options);
          this.name = name;
          this.lastModified = options?.lastModified || Date.now();
        }
      }
      (globalThis as any).File = FilePolyfill;
    } else {
      class DummyFile {
        name: string;
        lastModified: number;
        constructor(_chunks: any[] = [], name = 'file', options: any = {}) {
          this.name = name;
          this.lastModified = options?.lastModified || Date.now();
        }
      }
      (globalThis as any).File = DummyFile;
    }
  } catch {
    // Ignore polyfill fallback errors
  }
}

// 2. DOMMatrix & DOMMatrixReadOnly Polyfills (for pdfjs-dist / pdf-parse in Node 18)
if (typeof (globalThis as any).DOMMatrix === 'undefined') {
  class DOMMatrixPolyfill {
    a = 1; b = 0; c = 0; d = 1; e = 0; f = 0;
    m11 = 1; m12 = 0; m13 = 0; m14 = 0;
    m21 = 0; m22 = 1; m23 = 0; m24 = 0;
    m31 = 0; m32 = 0; m33 = 1; m34 = 0;
    m41 = 0; m42 = 0; m43 = 0; m44 = 1;
    is2D = true;
    isIdentity = true;
    constructor(init?: any) {
      if (Array.isArray(init) && init.length === 6) {
        this.a = init[0]; this.b = init[1]; this.c = init[2];
        this.d = init[3]; this.e = init[4]; this.f = init[5];
      }
    }
    multiply() { return this; }
    translate() { return this; }
    scale() { return this; }
    rotate() { return this; }
    inverse() { return this; }
    transformPoint(point: any) { return point || { x: 0, y: 0, z: 0, w: 1 }; }
    toFloat32Array() { return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }
    toFloat64Array() { return new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }
    toString() { return 'matrix(1, 0, 0, 1, 0, 0)'; }
  }
  (globalThis as any).DOMMatrix = DOMMatrixPolyfill;
  (globalThis as any).DOMMatrixReadOnly = DOMMatrixPolyfill;
}

// 3. DOMPoint & DOMPointReadOnly Polyfills
if (typeof (globalThis as any).DOMPoint === 'undefined') {
  class DOMPointPolyfill {
    x = 0; y = 0; z = 0; w = 1;
    constructor(x = 0, y = 0, z = 0, w = 1) {
      this.x = x; this.y = y; this.z = z; this.w = w;
    }
    matrixTransform() { return this; }
  }
  (globalThis as any).DOMPoint = DOMPointPolyfill;
  (globalThis as any).DOMPointReadOnly = DOMPointPolyfill;
}

// 4. DOMRect & DOMRectReadOnly Polyfills
if (typeof (globalThis as any).DOMRect === 'undefined') {
  class DOMRectPolyfill {
    x = 0; y = 0; width = 0; height = 0;
    top = 0; right = 0; bottom = 0; left = 0;
    constructor(x = 0, y = 0, width = 0, height = 0) {
      this.x = x; this.y = y; this.width = width; this.height = height;
      this.top = y; this.left = x; this.bottom = y + height; this.right = x + width;
    }
  }
  (globalThis as any).DOMRect = DOMRectPolyfill;
  (globalThis as any).DOMRectReadOnly = DOMRectPolyfill;
}

// 5. Path2D Polyfill
if (typeof (globalThis as any).Path2D === 'undefined') {
  class Path2DPolyfill {
    addPath() {}
    closePath() {}
    moveTo() {}
    lineTo() {}
    bezierCurveTo() {}
    quadraticCurveTo() {}
    arc() {}
    arcTo() {}
    ellipse() {}
    rect() {}
  }
  (globalThis as any).Path2D = Path2DPolyfill;
}
