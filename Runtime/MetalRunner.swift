//
//  MetalRunner.swift
//  YanGPULab
//
//  Created by Yan Xu on 2026-01-22.
//

import Metal
import QuartzCore

func median(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    let n = sorted.count
    if n == 0 { return 0 }
    if n % 2 == 1 {
        return sorted[n / 2]
    } else {
        return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

final class MetalRunner {
    func runVectorAdd() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("No GPU available")
            return
        }
        
        guard let queue = device.makeCommandQueue() else {
            print("Failed to create command queue")
            return
        }
        
        guard let library = device.makeDefaultLibrary() else {
            print("Failed to load default Metal library")
            return
        }
        
        guard let function = library.makeFunction(name: "vector_add") else {
            print("Failed to find kernel function: vector_add")
            return
        }
        
        let pipeline: MTLComputePipelineState
        do {
            pipeline = try device.makeComputePipelineState(function: function)
        } catch {
            print("Failed to create compute pipeline: \(error)")
            return
        }
        
        let N = 1_000_000
        
        var nValue = UInt32(N)
        
        guard let nBuffer = device.makeBuffer(bytes: &nValue, length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            print("Failed to create nBuffer")
            return
        }
        
        let bytes = N * MemoryLayout<UInt32>.size
        
        guard let aBuffer = device.makeBuffer(length: bytes, options: .storageModeShared),
              let bBuffer = device.makeBuffer(length: bytes, options: .storageModeShared),
              let outBuffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            print("Failed to create buffers")
            return
        }
        
        let a = aBuffer.contents().bindMemory(to: Float.self, capacity: N)
        let b = bBuffer.contents().bindMemory(to: Float.self, capacity: N)
        
        for i in 0..<N {
            a[i] = Float(i)
            b[i] = Float(i * 2)
        }
        
        do {
            let commandBuffer = queue.makeCommandBuffer()!
            let encoder = commandBuffer.makeComputeCommandEncoder()!
            
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(aBuffer, offset: 0, index: 0)
            encoder.setBuffer(bBuffer, offset: 0, index: 1)
            encoder.setBuffer(outBuffer, offset: 0, index: 2)
            encoder.setBuffer(nBuffer, offset: 0, index: 3)
            
            let gridSize = MTLSize(width: N, height: 1, depth: 1)
            let threadgroupSize = MTLSize(width: 256, height: 1, depth: 1)
            
            encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: threadgroupSize)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            print("Warm-up complete")
        }
        
        struct ResultRow {
            let n: Int
            let tpg: Int
            let runtimeMs: Double
            let elemsPerSec: Double
        }
        
        var results: [ResultRow] = []
        
        let trials = 7
        let candidates = [32, 64, 128, 256, 512]
        
        for tpg in candidates {
            var times: [Double] = []
            times.reserveCapacity(trials)
            
            for _ in 0..<trials {
                guard let commandBuffer = queue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    print("Failed to create commandBuffer/encoder")
                    return
                }
                
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(aBuffer, offset: 0, index: 0)
                encoder.setBuffer(bBuffer, offset: 0, index: 1)
                encoder.setBuffer(outBuffer, offset: 0, index: 2)
                encoder.setBuffer(nBuffer, offset: 0, index: 3)
                
                let gridSize = MTLSize(width: N, height: 1, depth: 1)
                let threadgroupSize = MTLSize(width: tpg, height: 1, depth: 1)
                
                encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: threadgroupSize)
                encoder.endEncoding()
                
                let t0 = CACurrentMediaTime()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                let t1 = CACurrentMediaTime()
                
                let ms = (t1 - t0) * 1000.0
                times.append(ms)
            }
            
            let med = median(times)
            let seconds = med / 1000.0
            let elemsPerSec = seconds > 0 ? Double(N) / seconds : 0
            
            results.append(ResultRow(n: N, tpg: tpg, runtimeMs: med, elemsPerSec: elemsPerSec))
            
            print("tpg=\(tpg) median=\(String(format: "%.3f", med)) ms (trials=\(trials))")
        }
        
        print("n,tpg,runtime_ms,elems_per_sec")
        for r in results {
            print("\(r.n),\(r.tpg),\(String(format: "%.3f", r.runtimeMs)),\(String(format: "%.0f", r.elemsPerSec))")
        }
        
        if let best = results.min(by: { $0.runtimeMs < $1.runtimeMs }) {
            print("BEST: tpg=\(best.tpg), runtime_ms=\(String(format: "%.3f", best.runtimeMs)), elems_per_sec=\(String(format: "%.0f", best.elemsPerSec))")
        }
    }
    
    func runReduce8() {
        guard let device = MTLCreateSystemDefaultDevice() else { print("No GPU"); return }
        guard let queue = device.makeCommandQueue() else { print("No queue"); return }
        guard let library = device.makeDefaultLibrary() else { print("No library"); return }
        
        guard let function = library.makeFunction(name: "reduce_sum_8") else {
            print("Kernel not found: reduce_sum_8")
            return
        }
        
        let pipeline: MTLComputePipelineState
        do {
            pipeline = try device.makeComputePipelineState(function: function)
        } catch {
            print("Pipeline error: \(error)")
            return
        }
        
        let N = 8;
        let aBytes = N * MemoryLayout<Float>.size
        guard let aBuffer = device.makeBuffer(length: aBytes, options: .storageModeShared) else {
            print("Failed aBuffer")
            return
        }
        
        let a = aBuffer.contents().bindMemory(to: Float.self, capacity: N)
        for i in 0..<N {
            a[i] = Float(i + 1)
        }
        
        guard let outBuffer = device.makeBuffer(length: MemoryLayout<Float>.size, options: .storageModeShared) else {
            print("Failed outBuffer")
            return
        }
        
        var nValue = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &nValue, length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            print("Failed nBuffer")
            return
        }
        
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            print("Failed commandBuffer/encoder")
            return
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aBuffer, offset: 0, index: 0)
        encoder.setBuffer(outBuffer, offset: 0, index: 1)
        encoder.setBuffer(nBuffer, offset: 0, index: 2)
        
        let gridSize = MTLSize(width: 8, height: 1, depth: 1)
        let threadgroupSize = MTLSize(width: 8, height: 1, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()
        
        let t0 = CACurrentMediaTime()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let t1 = CACurrentMediaTime()
        
        let out = outBuffer.contents().bindMemory(to: Float.self, capacity: 1)
        print("reduce_sum_8 result: \(out[0]) (expected 36)")
        print("Runtime \(String(format: "%.3f", (t1 - t0) * 1000.0)) ms")
    }
    
    func runReduceSumPartials() {
        guard let device = MTLCreateSystemDefaultDevice() else { print("No GPU"); return }
        guard let queue = device.makeCommandQueue() else { print("No queue"); return }
        guard let library = device.makeDefaultLibrary() else { print("No library"); return }
        
        guard let function = library.makeFunction(name: "reduce_sum_partials_256") else {
            print("Kernel not found: reduce_sum_partials_256")
            return
        }
        
        let pipeline: MTLComputePipelineState
        do {
            pipeline = try device.makeComputePipelineState(function: function)
        } catch {
            print("Pipeline error: \(error)")
            return
        }
        
        let N = 1_000_000
        let bytes = N * MemoryLayout<Float>.size
        
        guard let aBuffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            print("Failed aBuffer")
            return
        }
        
        let a = aBuffer.contents().bindMemory(to: Float.self, capacity: N)
        for i in 0..<N { a[i] = 1.0 }
        
        let TPG = 256
        
        let numThreadgroups = (N + TPG - 1) / TPG
        let partialBytes = numThreadgroups * MemoryLayout<Float>.size
        
        guard let partialsBuffer = device.makeBuffer(length: partialBytes, options: .storageModeShared) else {
            print("Failed partialsBuffer")
            return
        }
        
        var nValue = UInt32(N)
        guard let nBuffer = device.makeBuffer(bytes: &nValue, length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            print("Failed nBuffer")
            return
        }
        
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            print("Failed commandBuffer/encoder")
            return
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aBuffer, offset: 0, index: 0)
        encoder.setBuffer(partialsBuffer, offset: 0, index: 1)
        encoder.setBuffer(nBuffer, offset: 0, index: 2).self
        
        let gridThreads = numThreadgroups * TPG
        let gridSize = MTLSize(width: gridThreads, height: 1, depth: 1)
        let threadgroupSize = MTLSize(width: TPG, height: 1, depth: 1)
        encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()
        
        let t0 = CACurrentMediaTime()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let t1 = CACurrentMediaTime()
        
        print("GPU partial reduction runtime: \(String(format: "%3.f", (t1 - t0) * 1000.0)) ms")
        
        let partials = partialsBuffer.contents().bindMemory(to: Float.self, capacity: numThreadgroups)
        
        var total: Double = 0
        for i in 0..<numThreadgroups {
            total += Double(partials[i])
        }
        
        print("Sum = \(total) (expected \(Double(N))")
    }
    
    func runReduceSumStrided() {
        guard let device = MTLCreateSystemDefaultDevice() else { print("No GPU"); return }
        guard let queue = device.makeCommandQueue() else { print("No queue"); return }
        guard let library = device.makeDefaultLibrary() else { print("No library"); return }
        
        guard let function = library.makeFunction(name: "reduce_sum_partials_strided") else {
            print("Kernel not found: reduce_sum_partials_strided");
            return
        }
        
        let pipeline = try! device.makeComputePipelineState(function: function)
        
        let N = 1_000_003
        let bytes = N * MemoryLayout<Float>.size
        
        let aBuffer = device.makeBuffer(length: bytes, options: .storageModeShared)!
        let a = aBuffer.contents().bindMemory(to: Float.self, capacity: N)
        for i in 0..<N { a[i] = 1.0 }
        
        let tpg = 256;
        
        let numThreadgroups = 128
        let gridThreads = numThreadgroups * tpg
        
        let partialBytes = numThreadgroups * MemoryLayout<Float>.size
        let partialsBuffer = device.makeBuffer(length: partialBytes, options: .storageModeShared)!
        
        var nValue = UInt32(N)
        let nBuffer = device.makeBuffer(bytes: &nValue, length: MemoryLayout<UInt32>.size, options: .storageModeShared)!
        
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            print("Failed encoder"); return
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aBuffer, offset: 0, index: 0)
        encoder.setBuffer(partialsBuffer, offset: 0, index: 1)
        encoder.setBuffer(nBuffer, offset: 0, index: 2)
        
        let gridSize = MTLSize(width: gridThreads, height: 1, depth: 1)
        let threadgroupSize = MTLSize(width: tpg, height: 1, depth: 1)
        
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()
        
        let t0 = CACurrentMediaTime()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let t1 = CACurrentMediaTime()
        
        print("GPU strided reduction runtime: \(String(format: "%.3f", (t1 - t0) * 1000.0)) ms")
        
        let partials = partialsBuffer.contents().bindMemory(to: Float.self, capacity: numThreadgroups)
        var total: Double = 0
        for i in 0..<numThreadgroups {
            total += Double(partials[i])
        }
        
        print("Sum = \(total) (expected \(Double(N)))")
    }
}
