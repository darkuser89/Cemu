#pragma once

#include <QuartzCore/QuartzCore.hpp>

#include "Cafe/HW/Latte/Renderer/Metal/MetalCommon.h"
#include "util/math/vector2.h"

class MetalLayerHandle
{
public:
    MetalLayerHandle() = default;
    MetalLayerHandle(MTL::Device* device, const Vector2i& size, bool mainWindow);

    void Resize(const Vector2i& size);

    bool AcquireDrawable();

    void PresentDrawable(MTL::CommandBuffer* commandBuffer);

    CA::MetalLayer* GetLayer() const { return m_layer.get(); }

    CA::MetalDrawable* GetDrawable() const { return m_drawable; }

private:
    NS::SharedPtr<CA::MetalLayer> m_layer;
    float m_layerScaleX = 1.0f, m_layerScaleY = 1.0f;

    CA::MetalDrawable* m_drawable = nullptr;
};
