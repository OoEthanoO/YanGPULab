//
//  ContentView.swift
//  YanGPULab
//
//  Created by Yan Xu on 2026-01-22.
//

import SwiftUI

struct ContentView: View {
    var body: some View {
        VStack {
            Button("Run Strided Reduction") {
                MetalRunner().runReduceSumStrided()
            }
        }
        .padding()
    }
}

#Preview {
    ContentView()
}
