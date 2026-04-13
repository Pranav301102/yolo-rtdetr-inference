import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Object Detection Inference",
  description: "YOLOv8 + RT-DETR inference with TensorRT & ONNX acceleration",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-gray-50 min-h-screen">
        <nav className="bg-white border-b border-gray-200 px-6 py-3 flex items-center gap-6">
          <span className="font-bold text-gray-900">Detection Demo</span>
          <a href="/" className="text-sm text-gray-600 hover:text-gray-900">Detect</a>
          <a href="/benchmark" className="text-sm text-gray-600 hover:text-gray-900">Benchmark</a>
          <a href="/results" className="text-sm text-gray-600 hover:text-gray-900">Results</a>
        </nav>
        <main className="max-w-5xl mx-auto px-4 py-8">{children}</main>
      </body>
    </html>
  );
}
